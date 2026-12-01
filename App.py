
import os
import requests
import streamlit as st

st.set_page_config(
    page_title="RAG PDF Chat",
    page_icon="📄"
)

st.title("📄 Chat with your PDF")

BACKEND_URL = os.getenv("BACKEND_URL", "").rstrip("/")

if "document_ready" not in st.session_state:
    st.session_state.document_ready = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------- Sidebar: PDF upload ----------

with st.sidebar:
    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf"
    )

    if st.button("Process PDF"):
        if not BACKEND_URL:
            st.error("BACKEND_URL is missing in Railway.")
        elif uploaded_file is None:
            st.warning("Please select a PDF first.")
        else:
            try:
                with st.spinner("Uploading and processing PDF..."):
                    response = requests.post(
                        f"{BACKEND_URL}/upload",
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                "application/pdf"
                            )
                        },
                        timeout=300
                    )

                if response.status_code == 200:
                    result = response.json()

                    st.session_state.document_ready = True
                    st.session_state.chat_history = []

                    st.success(
                        f"PDF processed! "
                        f"{result.get('chunks_created', 0)} chunks created."
                    )
                else:
                    st.error(
                        f"PDF processing failed: {response.text}"
                    )

            except requests.exceptions.RequestException as e:
                st.error(f"Backend connection failed: {e}")

# ---------- Main chat area ----------

if not st.session_state.document_ready:
    st.warning("👈 Please upload and process a PDF first.")

else:
    st.success("PDF is ready. Ask questions below.")

    for role, message in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(message)

    query = st.chat_input("Ask something about the PDF...")

    if query:
        st.session_state.chat_history.append(
            ("user", query)
        )

        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Searching PDF and generating answer..."):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/ask",
                        json={
                            "question": query
                        },
                        timeout=180
                    )

                    if response.status_code == 200:
                        answer = response.json().get(
                            "answer",
                            "No answer returned by backend."
                        )

                        st.markdown(answer)

                        st.session_state.chat_history.append(
                            ("assistant", answer)
                        )
                    else:
                        st.error(
                            f"Question failed: {response.text}"
                        )

                except requests.exceptions.RequestException as e:
                    st.error(f"Backend connection failed: {e}")
