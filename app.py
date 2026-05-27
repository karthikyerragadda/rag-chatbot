import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# Page config
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Document Chatbot")
st.caption("Ask me anything about your document!")

# Load vector DB and model once, cache so it doesn't reload every message
@st.cache_resource
def load_chain():
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embedding_model
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)
    return retriever, llm

retriever, llm = load_chain()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if question := st.chat_input("Ask a question about your document..."):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            # Retrieve relevant chunks
            docs = retriever.invoke(question)
            context = "\n\n".join([doc.page_content for doc in docs])

            # Build prompt
            prompt = f"""You are a helpful assistant. Use the context below to answer
the question. If the answer isn't in the context, say "I don't know based on
the provided documents."

Context:
{context}

Question: {question}

Answer:"""

            # Call Claude
            response = llm.invoke(prompt)
            answer = response.content

            st.markdown(answer)

            # Show sources in an expandable section
            with st.expander("📄 Sources used"):
                for doc in docs:
                    st.write(f"**Page {doc.metadata.get('page', '?')}:**")
                    st.caption(doc.page_content[:200] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})