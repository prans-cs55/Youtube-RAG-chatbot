# Youtube-RAG-chatbot
# YouTube Video Q&A Chatbot using RAG

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about a YouTube video and receive answers based on its transcript.

I built this project as part of my learning journey in **Generative AI, LangChain, and Large Language Models** to understand how a RAG pipeline works in practice.

## Project Overview

Instead of sending a question directly to an LLM, this application retrieves relevant information from a YouTube video's transcript and uses that context to generate an answer.

## Architecture

```mermaid
flowchart TD
    A[YouTube Video URL] --> B[Fetch Transcript]
    B --> C[Text Chunking]
    C --> D[Gemini Embeddings]
    D --> E[FAISS Vector Store]
    F[User Question] --> G[Similarity Search]
    E --> G
    G --> H[Top 4 Relevant Chunks]
    H --> I[Gemini 2.5 Flash]
    F --> I
    I --> J[Generated Answer]
```

## Technology Stack

- **Python** – Core programming language
- **LangChain** – Text splitting and RAG pipeline components
- **YouTube Transcript API** – Transcript extraction
- **Google Gemini Embeddings** – Text embeddings
- **FAISS** – Vector storage and similarity search
- **Gemini 2.5 Flash** – Answer generation

## How It Works

1. **Transcript Extraction:** Fetches the transcript of a YouTube video.
2. **Text Chunking:** Uses LangChain's `RecursiveCharacterTextSplitter` with a chunk size of 1000 and overlap of 200.
3. **Embedding Generation:** Converts transcript chunks into vector representations using `gemini-embedding-001`.
4. **Vector Storage:** Stores the embeddings in a FAISS vector store.
5. **Retrieval:** Finds the four most relevant transcript chunks for a user's question.
6. **Answer Generation:** Sends the retrieved context and question to `gemini-2.5-flash` to generate a context-grounded response.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_NAME
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## API Key Setup

Create a Google Gemini API key through Google AI Studio.

Set your API key as an environment variable:

```python
import os
os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY"
```

**Important:** Never upload your actual API key to GitHub. Use environment variables or a `.env` file, and exclude `.env` from version control.

## Learning Outcomes

Through this project, I explored:

- The fundamentals of Retrieval-Augmented Generation.
- How text embeddings represent semantic meaning.
- Why chunking is important in retrieval pipelines.
- How vector databases support similarity search.
- How LangChain connects retrieval and generation components.

## Future Improvements

- Add a Streamlit-based user interface.
- Improve retrieval quality and experiment with different chunking strategies.
- Add support for multiple video sources.

---

*Built as a hands-on learning project while exploring LangChain and Generative AI.*
<img width="2676" height="1558" alt="image" src="https://github.com/user-attachments/assets/9afd0a7c-d432-40e8-8622-7b094235dc2e" />
