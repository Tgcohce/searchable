# Document Search & RAG Chatbot System

A privacy-first, open-source document search engine with AI chatbot capabilities using Retrieval-Augmented Generation (RAG).

## Features

- **Document Ingestion**: Support for PDFs (including scanned), Word docs, Excel/CSV, text files, and images
- **Hybrid Search**: Combines keyword (SQLite FTS5) and semantic (embedding-based) search
- **AI Chatbot**: RAG-powered chatbot with mandatory source citations
- **Privacy-First**: Local processing, no cloud dependencies by default
- **Easy Deployment**: Simple Streamlit UI for non-technical users

## Architecture

```
├── backend/           # FastAPI server and core logic
├── frontend/          # Streamlit UI
├── scripts/           # Utility scripts
├── data/             # Document storage and indexes
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Start the backend server:
   ```bash
   cd backend
   python main.py
   ```

3. Launch the Streamlit UI:
   ```bash
   cd frontend
   streamlit run app.py
   ```

## Tech Stack

- **Backend**: FastAPI, SQLite, FAISS
- **Frontend**: Streamlit
- **OCR**: ocrmypdf + Tesseract
- **Embeddings**: nomic-embed-text (local)
- **LLM**: Configurable (OpenAI, Claude, local models)

## License

MIT License - See LICENSE file for details
