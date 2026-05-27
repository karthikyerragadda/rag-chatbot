# RAG Document Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions about your own documents using LangChain, ChromaDB, and Claude.

## How it works
1. Documents are loaded, chunked, and embedded into a local vector database
2. When a question is asked, the most relevant chunks are retrieved
3. Claude answers the question using only the retrieved context

## Tech Stack
- Python
- LangChain
- ChromaDB
- HuggingFace Embeddings (all-MiniLM-L6-v2)
- Anthropic Claude API
- Streamlit

## Setup
1. Clone the repo
2. Create a virtual environment and install dependencies:
   pip install -r requirements.txt
3. Add your Anthropic API key to a .env file:
   ANTHROPIC_API_KEY=your_key_here
4. Add your PDF to the docs/ folder
5. Run the ingestion pipeline:
   python ingest.py
6. Launch the app:
   streamlit run app.py 
