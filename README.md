# RAG-Powered Search Engine

An end-to-end implementation of a Retrieval-Augmented Generation (RAG) search engine. This project utilizes FastAPI for the backend deployment and LangChain for handling document ingestion, embedding, and LLM querying.

## Features
* **Multi-Provider LLM Support:** Easily toggle between Groq, HuggingFace, and local Ollama models via `.env` configuration.
* **Local Vector Storage:** Uses ChromaDB for fast, local embedding retrieval.
* **Multi-Format Ingestion:** Supports `.txt`, `.pdf`, and `.docx` file uploads.

## Setup Instructions

1. **Clone or Extract the Repository:**
   Ensure all files  are extracted from the zip folder.

2. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt


## Configure the Environment:
1. **Open the .env file and set AI_PROVIDER to your preferred LLM host (ollama, groq, or huggingface).**
Ensure you add your respective API keys if using a cloud provider.  

2. **Run the Application:Start the FastAPI server using Uvicorn.**

uvicorn main:app --reload

## API Endpoints
1. GET /health - Check if the API is running.

2. POST /upload - Upload a document (.txt, .pdf, .docx) to be chunked and stored in the vector database.

3. POST /ask - Send a JSON payload {"question": "Your question here"} to query the LLM based on the uploaded documents.

