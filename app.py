!pip install -q gradio

import os
import re
import gradio as gr
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

# Uses the GEMINI_API_KEY already set 
PROMPT = PromptTemplate(
    template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""",
    input_variables=["context", "question"],
)


def extract_video_id(url_or_id: str) -> str | None:
    url_or_id = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id

    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"shorts\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    return None


def extract_answer_text(response) -> str:
    if isinstance(response.content, list):
        return " ".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(response.content)


def process_video(url_or_id: str):
    vid = extract_video_id(url_or_id)
    if not vid:
        return None, "❌ Invalid YouTube URL or Video ID.", []

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(vid)
        transcript_text = " ".join(snippet.text for snippet in transcript)

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript_text])

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vector_store = FAISS.from_documents(chunks, embeddings)

        return vector_store, f"✅ Indexed {len(chunks)} chunks for video `{vid}`.", []
    except Exception as e:
        return None, f"❌ Error: {e}", []


def chat_with_video(message: str, history: list, vector_store):
    if vector_store is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "Please process a YouTube video first."})
        return "", history

    try:
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )
        retrieved_docs = retriever.invoke(message)
        context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        final_prompt = PROMPT.invoke({"context": context_text, "question": message})
        response = llm.invoke(final_prompt)
        answer = extract_answer_text(response)
    except Exception as e:
        answer = f"❌ Error generating answer: {e}"

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return "", history


with gr.Blocks(title="YouTube RAG Chatbot") as demo:
    gr.Markdown("## 🎥 YouTube Video RAG Chatbot")
    vector_store_state = gr.State(None)

    with gr.Row():
        video_input = gr.Textbox(
            label="YouTube URL or Video ID",
            placeholder="https://www.youtube.com/watch?v=plHOtaqW1Ig",
            scale=4,
        )
        process_btn = gr.Button("Process Video", variant="primary", scale=1)

    status_box = gr.Markdown("Enter a YouTube URL or ID above to begin.")

    chatbot = gr.Chatbot(height=400)
    msg_input = gr.Textbox(
        label="Ask a question about the video",
        placeholder="What is meant by augmented?",
    )
    clear_btn = gr.Button("Clear Chat")

    process_btn.click(
        fn=process_video,
        inputs=[video_input],
        outputs=[vector_store_state, status_box, chatbot],
    )

    msg_input.submit(
        fn=chat_with_video,
        inputs=[msg_input, chatbot, vector_store_state],
        outputs=[msg_input, chatbot],
    )

    clear_btn.click(fn=lambda: [], outputs=[chatbot])

# Launches directly inside the Jupyter Notebook output cell
demo.launch()
