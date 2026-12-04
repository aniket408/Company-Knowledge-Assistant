import uuid
import logging

from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import UPLOADED_DIR
from backend.rag_engine import (
    ingest_pdf,
    ask_question,
    list_documents
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Company Knowledge Assistant",
    description="AI-powered document question answering using RAG and LLM",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)

@app.get("/health")
def health_check():
    return {
        "status": "running",
        "application": "Company Knowledge Assistant"
    }

@app.post("/upload")
def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    original_name = Path(file.filename).name

    if Path(original_name).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    file_bytes = file.file.read()
    MAX_FILE_SIZE = 20 * 1024 * 1024

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum PDF size is 20 MB"
        )

    if not file_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file"
        )

    document_id = str(uuid.uuid4())
    stored_name = f"{document_id}.pdf"
    pdf_path = UPLOADED_DIR / stored_name

    try:
        pdf_path.write_bytes(file_bytes)

        result = ingest_pdf(
            pdf_path,
            original_name
        )

        return {
            "message": "Document uploaded and indexed successfully",
            "document": result
        }

    except Exception as error:
        logger.exception("PDF processing failed")
        pdf_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        ) from error

    finally:
        file.file.close()

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        result = ask_question(
            request.question,
            request.top_k
        )

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as error:
        logger.exception("Question answering failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer. Check backend logs."
        ) from error

@app.get("/documents")
def get_documents():
    try:
        documents = list_documents()

        return {
            "total_documents": len(documents),
            "documents": documents
        }

    except Exception as error:
        logger.exception("Document listing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve documents"
        ) from error