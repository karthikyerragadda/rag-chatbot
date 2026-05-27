from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# 1. Load the vector DB from disk
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

# 2. Create a retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Set up Claude
llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)

# 4. Ask questions in a loop
print("RAG Q&A ready. Type 'quit' to exit.\n")
while True:
    question = input("You: ")
    if question.lower() == "quit":
        break

    # Retrieve relevant chunks
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Build the prompt
    prompt = f"""You are a helpful assistant. Use the context below to answer
the question. If the answer isn't in the context, say "I don't know based on
the provided documents."

Context:
{context}

Question: {question}

Answer:"""

    # Call Claude
    response = llm.invoke(prompt)
    print(f"\nAssistant: {response.content}")

    # Show sources
    print("\n--- Sources used ---")
    for doc in docs:
        print(f"  Page {doc.metadata.get('page', '?')}: {doc.page_content[:100]}...")
    print()