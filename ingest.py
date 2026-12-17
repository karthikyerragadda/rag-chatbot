from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. LOAD - read every PDF in docs/
loader = PyPDFDirectoryLoader("docs/")
pages = loader.load()
print(f"Loaded {len(pages)} pages from docs/")

# 2. CHUNK - split into smaller pieces
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(pages)
print(f"Split into {len(chunks)} chunks")

# 3. EMBED - convert chunks to vectors
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# 4. STORE - save to local vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("✅ Done! Vector database saved to ./chroma_db")
