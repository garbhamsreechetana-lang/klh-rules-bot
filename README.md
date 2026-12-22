# KLH Academic Rules Assistant

A RAG chatbot that answers questions from `KLH_Document.pdf` and cites section and page.

## Run locally
    pip install -r requirements.txt
    export GEMINI_API_KEY=your_key        # Windows: set GEMINI_API_KEY=your_key
    streamlit run app.py

## Deploy on Render (free web service)
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Environment variables: `GEMINI_API_KEY`, `PYTHON_VERSION=3.13.5`

## Files
- `app.py`: web portal
- `rag.py`: ingestion, chunking, retrieval, answering
- `NOTE.md`: design note
