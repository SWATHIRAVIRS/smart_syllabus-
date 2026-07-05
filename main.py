import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- PAGE CONFIG ---
st.set_page_config(page_title="Smart Syllabus AI", page_icon="🎓")

# --- SIDEBAR ---
with st.sidebar:
    st.title("Settings")
    api_key = st.text_input("Enter OpenRouter API Key", type="password")
    st.info("How to use: Enter key -> Upload PDF -> Ask questions!")

# --- MAIN APP ---
st.title("🎓 Smart Syllabus AI")
uploaded_file = st.file_uploader("Upload your syllabus PDF", type="pdf")

if uploaded_file and api_key:
    try:
        with st.status("🧠 Analyzing syllabus...", expanded=True) as status:

            # Save temp file
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getvalue())

            # 1. Load and Split
            st.write("📄 Loading PDF...")
            loader = PyPDFLoader("temp.pdf")
            data = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=150
            )
            chunks = text_splitter.split_documents(data)

            # 2. Build Knowledge Base using FREE local HuggingFace embeddings
            st.write("🔍 Building knowledge base...")
            embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2"  # Free, fast, runs locally — no API key needed
            )
            vectorstore = FAISS.from_documents(chunks, embeddings)
            retriever = vectorstore.as_retriever()

            # 3. Setup AI Brain via OpenRouter
            st.write("🤖 Setting up AI...")
            llm = ChatOpenAI(
            model="google/gemini-2.0-flash-001",
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,  # optional but clean
            default_headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Smart Syllabus AI",
            }
            )

            # 4. Define the RAG Chain
            prompt = PromptTemplate.from_template(
                "Use the following context to answer the question.\n\n"
                "Context: {context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            )

            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)

            qa_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            status.update(label="✅ Syllabus Ready!", state="complete")

        # --- CHAT INTERFACE ---
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])

        if user_query := st.chat_input("Ask a question about your course:"):
            st.session_state.messages.append({"role": "user", "content": user_query})
            st.chat_message("user").write(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = qa_chain.invoke(user_query)
                st.write(response)
                st.session_state.messages.append({"role": "assistant", "content": response})

    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("💡 Make sure your OpenRouter API key is valid and you have pip installed: "
                "sentence-transformers, langchain-huggingface")