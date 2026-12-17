# RAG Document Chatbot

![Python](https://img.shields.io/badge/Python-3.10+-8B6F47?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-community-A0826D)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-C4A484)
![Claude](https://img.shields.io/badge/Claude-Haiku%204.5-D4A373)
![License](https://img.shields.io/badge/license-MIT-6B5B4B)

Ask questions about your own PDFs and get answers grounded in them, with the source passages shown under every answer. Built with LangChain, ChromaDB, local sentence-transformer embeddings and Claude.

## How it works

```
 docs/*.pdf ──► chunk (500 chars, 50 overlap) ──► embed (all-MiniLM-L6-v2) ──► ChromaDB
                                                                                 │
 question ──► embed ──► top-3 similar chunks ◄───────────────────────────────────┘
                              │
                              ▼
                 Claude answers from those chunks only
                 (says "I don't know" if the answer isn't there)
```

1. **Ingest** (`ingest.py`): load every PDF in `docs/`, split it into overlapping chunks, embed each chunk locally and store the vectors in `chroma_db/`.
2. **Retrieve**: embed the question and fetch the 3 closest chunks.
3. **Answer**: Claude gets the question plus those chunks and is told to answer only from them.
4. **Show sources**: the page number and text of each chunk used are displayed with the answer.

## Project structure

| File | Purpose |
|---|---|
| `ingest.py` | Builds the vector database from the PDFs in `docs/` |
| `app.py` | Streamlit chat interface |
| `query.py` | The same pipeline as a terminal chat |
| `docs/rag_guide.pdf` | Sample document so the app works out of the box |

## Quick start

```bash
git clone https://github.com/karthikyerragadda/rag-chatbot.git
cd rag-chatbot
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then add your ANTHROPIC_API_KEY
python ingest.py              # builds ./chroma_db from docs/
streamlit run app.py
```

Try asking *"What chunk size does the ingestion pipeline use?"* or *"What are common failure modes of RAG?"* against the sample document. To use your own documents, drop PDFs into `docs/` and run `python ingest.py` again.

## Limitations and next steps

- Pure vector search: questions phrased very differently from the document can miss the right chunk. Hybrid (keyword + vector) search would help.
- No reranking: the top-3 chunks go straight to the model.
- Re-running `ingest.py` adds to the existing database; delete `chroma_db/` first for a clean rebuild.
- No evaluation set yet for measuring retrieval and answer quality.

## License

MIT
