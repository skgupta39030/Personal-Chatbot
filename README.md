# Personal Chatbot

A Streamlit-based conversational chatbot that answers questions about you based on documents in the `data/` folder using RAG (Retrieval-Augmented Generation) and vectorization for fast data retrieval. It uses caching to instantly answer similar questions without querying the LLM again. The app integrates with Ollama for local LLM usage and provides an option to download the conversation as a PDF.

## Project Structure

- `app.py`: The main Streamlit application handling the UI and chat interface.
- `chatbot.py`: Contains the logic for creating the QA chain and handling cached responses.
- `ingest.py`: Handles document loading, processing, and creating/saving the FAISS vector index.
- `data/`: Folder containing your PDF and Word documents.
- `faiss_index/`: Auto-generated folder storing the FAISS vector index (created on first run).

## Features

- **Document Ingestion**: Loads and processes PDF and Word documents from the `data/` folder.
- **Vectorization and RAG**: Uses FAISS vector store and Ollama embeddings for efficient retrieval.
- **Caching**: Caches responses for similar questions to improve performance.
- **Local LLM**: Uses Ollama with llama3 model for generating answers.
- **PDF Export**: Allows downloading the entire conversation as a PDF.

## Prerequisites

- Python 3.8+
- Ollama installed and running locally
- Required models: `llama3` and `nomic-embed-text` (pull them with `ollama pull llama3` and `ollama pull nomic-embed-text`)

## Installation

1. Clone or download the project.
2. Create a virtual environment: `python -m venv .venv`
3. Activate the virtual environment: `.venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`

## Usage

1. Ensure Ollama is running: `ollama serve`
2. Place your documents (PDFs and DOCX) in the `data/` folder.
3. Run the app: `streamlit run app.py`
4. Open the provided URL in your browser (typically `http://localhost:8501`).
5. The app will automatically create the FAISS index on first run (may take a few minutes).
6. Start chatting! Ask questions about the content in your documents.
7. Use the "Download Conversation as PDF" button to save the chat history.

## How It Works

- **Ingestion**: `ingest.py` loads documents, splits them into chunks, creates embeddings, and saves the FAISS index.
- **Chatbot Logic**: `chatbot.py` sets up the QA chain with retrieval and caching for efficient responses.
- **UI**: `app.py` provides the Streamlit interface, loads the pre-built index, and manages the conversation flow.
- Documents are processed once and the index is reused for subsequent runs, making startup faster after the initial setup.
