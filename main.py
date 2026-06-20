# -*- coding: utf-8 -*-


from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import os
from rag_engine import RAGEngine

# Initialize the FastAPI application
app = FastAPI(title="RAG Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the RAG engine which handles all LangChain and ChromaDB logic
rag = RAGEngine()


class QueryRequest(BaseModel):
    # Pydantic model to enforce structured JSON input for the /ask endpoint
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        # Create a temporary file to save the uploaded document locally
        # This is required because LangChain loaders need a physical file path to parse text
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        # Pass the temporary file path to the RAG engine for chunking and embedding
        result = rag.ingest_document(tmp_path, file.filename)
        # Clean up the temporary file to prevent storage leaks
        os.unlink(tmp_path)
        return {"status": "success", **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ask")
def ask(req: QueryRequest):
    # Retrieve the context from ChromaDB and pass it to the selected LLM to generate an answer
    try:
        return rag.query(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


