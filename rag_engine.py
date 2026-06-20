# -*- coding: utf-8 -*-


from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader, TextLoader
)
from dotenv import load_dotenv
import os

load_dotenv()


def _get_llm():
    # Dynamically select the LLM provider based on the .env configuration
    # Options natively supported in this project: ollama, groq, huggingface 
    provider = os.getenv("AI_PROVIDER", "ollama").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=os.getenv("GROQ_LLM_MODEL", "llama-3.1-8b-instant"),
            temperature=0,
        )

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEndpoint
        return HuggingFaceEndpoint(
            repo_id=os.getenv("HF_LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.2"),
            huggingfacehub_api_token=os.getenv("HF_API_TOKEN"),
            temperature=0.1,
            max_new_tokens=512,
        )

    # Default: Ollama (local)
    from langchain_ollama import ChatOllama
    return ChatOllama(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_LLM_MODEL", "mistral"),
        temperature=0,
    )


def _get_embeddings():
    provider = os.getenv("AI_PROVIDER", "ollama").lower()

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        )

    # Groq and HuggingFace both use local sentence-transformers for embeddings
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=os.getenv(
            "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )


class RAGEngine:
    def __init__(self):
        # Initialize embeddings and the selected LLM model
        self.embeddings = _get_embeddings()
        self.llm = _get_llm()

         # Configure the text splitter to break large documents into manageable chunks
         # Chunk size and overlap are controlled via environment variables
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", 1000)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 200)),
        )
        # Initialize ChromaDB as the local vector store for persisting document embeddings
        self.db = Chroma(
            persist_directory=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
            embedding_function=self.embeddings,
        )

    def ingest_document(self, path, filename):
        ext = filename.rsplit(".", 1)[-1].lower()
        loaders = {"pdf": PyPDFLoader, "docx": Docx2txtLoader, "txt": TextLoader}
        loader = loaders.get(ext, TextLoader)(path)

        docs = loader.load()
        chunks = self.splitter.split_documents(docs)

        for chunk in chunks:
            chunk.metadata["source"] = filename

        self.db.add_documents(chunks)
        return {"chunks": len(chunks), "filename": filename}

    def query(self, question):
        # Create a retriever that fetches the top K most similar chunks from ChromaDB
        retriever = self.db.as_retriever(
            search_kwargs={"k": int(os.getenv("TOP_K_RESULTS", 5))}
        )

        # Build a RetrievalQA chain that connects the retrieved context to the LLM
        qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
        )

        result = qa.invoke({"query": question})
        sources = list({
            d.metadata.get("source", "") for d in result["source_documents"]
        })

        return {"response": result["result"], "sources": sources}

    def reset(self):
        import shutil
        db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        if os.path.exists(db_path):
            shutil.rmtree(db_path)
        self.__init__()
        return {"status": "cleared"}