import uuid
import logging

from pathlib import Path
from datetime import datetime, timezone

import chromadb

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from backend.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    CHROMA_DIR
)


# ==================================================
# LOGGING CONFIGURATION
# ==================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==================================================
# GROQ CLIENT CONFIGURATION
# ==================================================

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing in .env file")

groq_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


# ==================================================
# EMBEDDING MODEL
# ==================================================

logger.info("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

logger.info("Embedding model loaded successfully")


# ==================================================
# CHROMADB CONFIGURATION
# ==================================================

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = chroma_client.get_or_create_collection(
    name="company_documents",
    metadata={"hnsw:space": "cosine"}
)


# ==================================================
# PDF TEXT EXTRACTION
# ==================================================

def extract_pdf_text(pdf_path: str):

    logger.info("Extracting text from PDF: %s", pdf_path)

    reader = PdfReader(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            extracted_pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

    if not extracted_pages:
        raise ValueError("No readable text found in PDF")

    return extracted_pages


# ==================================================
# TEXT CHUNKING
# ==================================================

def split_text(text: str):

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = end - CHUNK_OVERLAP

    return chunks


# ==================================================
# PDF INGESTION
# ==================================================

def ingest_pdf(pdf_path: str, filename: str = None):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError("PDF file not found")

    if filename is None:
        filename = pdf_path.name

    logger.info("Processing PDF: %s", filename)

    extracted_pages = extract_pdf_text(str(pdf_path))

    document_id = str(uuid.uuid4())

    documents = []
    metadatas = []
    ids = []

    for page in extracted_pages:

        page_chunks = split_text(page["text"])

        for chunk_index, chunk in enumerate(page_chunks):

            chunk_id = str(uuid.uuid4())

            documents.append(chunk)

            metadatas.append({
                "document_id": document_id,
                "filename": filename,
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "uploaded_at": datetime.now(
                    timezone.utc
                ).isoformat()
            })

            ids.append(chunk_id)

    if not documents:
        raise ValueError("No text chunks generated from PDF")

    logger.info("Generating embeddings...")

    embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    logger.info(
        "Successfully stored %s chunks",
        len(documents)
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "total_chunks": len(documents),
        "total_pages": len(extracted_pages)
    }


# ==================================================
# DOCUMENT RETRIEVAL
# ==================================================

def retrieve_documents(question: str, top_k: int = TOP_K):

    logger.info("Retrieving relevant documents")

    if collection.count() == 0:
        return []

    question_embedding = embedding_model.encode(
        question,
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        similarity = 1 - distance

        retrieved_chunks.append({
            "text": document,
            "metadata": metadata,
            "similarity": similarity
        })

    return retrieved_chunks


# ==================================================
# ANSWER GENERATION USING GROQ
# ==================================================

def generate_answer(question: str, retrieved_chunks: list):

    if not retrieved_chunks:

        return {
            "answer": "The requested information is not available in the uploaded documents.",
            "sources": []
        }

    relevant_chunks = [
        chunk for chunk in retrieved_chunks
        if chunk["similarity"] >= 0.20
    ]

    if not relevant_chunks:

        return {
            "answer": "The requested information is not available in the uploaded documents.",
            "sources": []
        }

    context_parts = []
    sources = []

    for chunk in relevant_chunks:

        metadata = chunk["metadata"]

        context_parts.append(
            f"""
            Source: {metadata.get('filename', 'Unknown')}
            Page: {metadata.get('page_number', 'Unknown')}

            Content:
            {chunk['text']}
            """
        )

        sources.append({
            "filename": metadata.get("filename"),
            "page_number": metadata.get("page_number"),
            "similarity": round(chunk["similarity"], 4)
        })

    context = "\n\n".join(context_parts)

    instructions = """
    You are a Company Knowledge Assistant.

    Answer questions using ONLY the provided document context.

    Rules:

    1. Use only the information available in the context.
    2. Do not invent facts or information.
    3. If the answer is not available in the context,
       clearly say that the information is not available
       in the uploaded documents.
    4. Give clear and accurate answers.
    5. Use simple and professional language.
    6. Do not use external knowledge.
    """

    prompt = f"""
    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {question}

    Answer the question using the document context.
    """

    logger.info("Generating answer using Groq")

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": instructions
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=700
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": sources
    }


# ==================================================
# ASK QUESTION
# ==================================================

def ask_question(question: str, top_k: int = TOP_K):

    logger.info("Received question: %s", question)

    retrieved_chunks = retrieve_documents(
        question=question,
        top_k=top_k
    )

    result = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks
    )

    return result


# ==================================================
# LIST UPLOADED DOCUMENTS
# ==================================================

def list_documents():

    if collection.count() == 0:
        return []

    results = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in results.get("metadatas", []):

        document_id = metadata.get("document_id")

        if document_id not in documents:

            documents[document_id] = {
                "document_id": document_id,
                "filename": metadata.get("filename"),
                "uploaded_at": metadata.get("uploaded_at"),
                "total_chunks": 0
            }

        documents[document_id]["total_chunks"] += 1

    return list(documents.values())