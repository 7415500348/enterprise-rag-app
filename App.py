
import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="RAG PDF Chat",
    page_icon="📄"
)

st.title("📄 Chat with your PDF")

# ---------- Session state ----------
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------- Load models once ----------
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    return ChatGoogleGenerativeAI(
        model=os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        ),
        google_api_key=api_key,
        temperature=0
    )

embedding_model = load_embedding_model()
llm = load_llm()

# ---------- Prompt ----------
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

# ---------- Sidebar: PDF upload ----------
with st.sidebar:
    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf"
    )

    if uploaded_file is not None:
        if st.button("Process PDF"):
            tmp_path = None

            try:
                with st.spinner("Reading and indexing PDF..."):

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    # Load PDF
                    loader = PyPDFLoader(tmp_path)
                    docs = loader.load()

                    if not docs:
                        st.error("No readable content found in PDF.")
                    else:
                        # Split documents
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000,
                            chunk_overlap=200
                        )

                        chunks = splitter.split_documents(docs)

                        if not chunks:
                            st.error("No text chunks created.")
                        else:
                            # Create vector database
                            vectorstore = Chroma.from_documents(
                                documents=chunks,
                                embedding=embedding_model,
                                persist_directory="chroma_db"
                            )

                            # Create retriever
                            retriever = vectorstore.as_retriever(
                                search_type="mmr",
                                search_kwargs={
                                    "k": 4,
                                    "fetch_k": 10,
                                    "lambda_mult": 0.5
                                }
                            )

                            st.session_state.retriever = retriever
                            st.session_state.chat_history = []

                            st.success(
                                f"PDF processed! {len(chunks)} chunks created."
                            )

            except Exception as e:
                st.error(f"PDF processing failed: {e}")

            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

    if st.session_state.retriever is not None:
        st.info("✅ PDF is ready. Ask questions below.")

# ---------- Main chat area ----------
if st.session_state.retriever is None:

    st.warning("👈 Please upload and process a PDF first.")

else:

    # Show previous chat messages
    for role, message in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(message)

    query = st.chat_input("Ask something about the PDF...")

    if query:

        # Display user question
        st.session_state.chat_history.append(
            ("user", query)
        )

        with st.chat_message("user"):
            st.write(query)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:
                    # Retrieve relevant document chunks
                    docs = st.session_state.retriever.invoke(query)

                    # Build context
                    context = "\n\n".join(
                        doc.page_content for doc in docs
                    )

                    # Create final prompt
                    final_prompt = prompt.invoke(
                        {
                            "context": context,
                            "question": query
                        }
                    )

                    # Call LLM
                    response = llm.invoke(final_prompt)

                    # Extract response text
                    content = response.content

                    if isinstance(content, list):
                        answer_parts = []

                        for item in content:
                            if isinstance(item, dict):
                                if item.get("type") == "text":
                                    answer_parts.append(
                                        item.get("text", "")
                                    )

                            elif isinstance(item, str):
                                answer_parts.append(item)

                        answer = "\n\n".join(answer_parts)

                    else:
                        answer = str(content)

                    # Display answer
                    st.markdown(answer)

                    # Save assistant response
                    st.session_state.chat_history.append(
                        ("assistant", answer)
                    )

                except Exception as e:
                    st.error(f"Answer generation failed: {e}")

