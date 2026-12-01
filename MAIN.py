
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = FastAPI(title="Enterprise RAG API")

# ---------- Configuration ----------

CHROMA_PATH = os.getenv(
    "CHROMA_PATH",
    "/app/data/chroma"
)

COLLECTION_NAME = "enterprise_rag"

os.makedirs(CHROMA_PATH, exist_ok=True)

# Support either variable name in Railway
GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("GOOGLE_API_KEY")
)

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY or GOOGLE_API_KEY is missing"
    )

# ---------- Embedding model ----------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------- ChromaDB ----------

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_PATH,
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# ---------- Gemini ----------

llm = ChatGoogleGenerativeAI(
    model=os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ),
    google_api_key=GEMINI_API_KEY,
    temperature=0
)

# ---------- Prompt ----------

prompt = ChatPromptTemplate.from_messages([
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
])

# ---------- Request models ----------

class QuestionRequest(BaseModel):
    question: str


# ---------- Routes ----------

@app.get("/")
def home():
    return {
        "message": "Enterprise RAG API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "chroma_path": CHROMA_PATH
    }


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    global vectorstore, retriever

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file"
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:
            temp_file.write(file.file.read())
            temp_path = temp_file.name

        # Load PDF
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        if not documents:
            raise HTTPException(
                status_code=400,
                detail="No readable content found in PDF"
            )

        # Split PDF into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks created from PDF"
            )

        # Replace the previous document collection
        vectorstore.delete_collection()

        # Create new collection and save embeddings
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_PATH
        )

        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )

        return {
            "message": "PDF processed successfully",
            "filename": file.filename,
            "chunks_created": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(e)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        query = request.question.strip()

        if not query:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        docs = retriever.invoke(query)

        if not docs:
            return {
                "answer": "I could not find the answer in the document."
            }

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        response = llm.invoke(final_prompt)

        content = response.content

        if isinstance(content, list):
            answer = "\n".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict)
                and item.get("type") == "text"
            )
        else:
            answer = str(content)

        return {
            "answer": answer
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {str(e)}"
        )
