Enterprise Knowledge Explorer (High-Precision RAG System)A production-grade Retrieval-Augmented Generation (RAG) architecture built to handle general knowledge query processing at scale. This project bypasses the limitations of vanilla semantic vector search by introducing a decoupled offline/online pipeline, database-level metadata filtering, and an independent local Cross-Encoder reranking model for high-precision context retrieval.🏗️ System Architecture & Engineering ChoicesThe system is separated into two decoupled operational flows to maximize sub-second query execution latency:1. Offline Ingestion Pipeline (Data Engineering Layer)Memory-Safe Streaming Ingestion: Utilizes Hugging Face Dataset streaming (streaming=True) to process massive data (Wikipedia dump) row-by-row into memory on-the-fly, entirely bypassing local disk capacity limitations (as captured during execution in image_626c00.png).Vector Vectorization & Bulk Inserts: Text is split using a RecursiveCharacterTextSplitter (chunk size: 800, overlap: 100) and embedded simultaneously using a local all-MiniLM-L6-v2 transformer model. Chunks are batched and bulk-inserted into PostgreSQL using execute_values to compress network load.2. Online Retrieval Engine (AI Orchestration Layer)Metadata Pre-Filtering: Implements strict database-level query routing (WHERE category = %s) over PostgreSQL 17 utilizing the pgvector spatial distance extension (<=>). This screens millions of unneeded vectors prior to spatial distance math execution.Cross-Encoder Reranking Gatekeeper: The system pulls the top 15 broad candidate text vectors from the DB and feeds them alongside the query into a local mixedbread-ai/mxbai-rerank-xsmall-v1 model to grade absolute relevance, filtering out any context failing to meet the RELEVANCE_THRESHOLD.Deterministic Guardrails: Implements zero-temperature completion structures backed by strict prompt constraints via Groq (llama3-8b-8192) to guarantee that if zero relevant context passes the reranker, the LLM safely defaults to an informative fallback string rather than hallucinating facts.🛠️ Technology StackBackend Framework: Python, FastAPI, Uvicorn, PydanticFrontend Dashboard: React.js, Vite, Lucide-ReactDatabase Engine: PostgreSQL 17 + pgvector extensionMachine Learning Models: Hugging Face sentence-transformers (all-MiniLM-L6-v2, mxbai-rerank-xsmall-v1)Inference Pipeline: Groq SDK (LLaMA 3 8B Orchestration)📁 Project Directory LayoutThe workspace is organized into a clean, decoupled full-stack layout as illustrated in image_0b8f39.png:RAG/
├── backend/
│   ├── main.py          # FastAPI application server & routing
│   ├── ingest.py        # Streaming dataset downloader & chunk vectorization
│   └── requirements.txt # Python package requirements
├── frontend/
│   ├── src/
│   │   ├── App.jsx      # React interface containing domain selectors
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
└── README.md            # You are here
🚀 Local Installation & Manual Setup1. Database InitializationLog into your local PostgreSQL instance and execute the schema initialization:CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE document_chunks (
    id SERIAL PRIMARY KEY,
    document_title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384),
    category VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Optimization: Create HNSW index for high-speed cosine similarity lookup
CREATE INDEX ON document_chunks USING hnsw (embedding vector_cosine_ops);
2. Core Backend SetupNavigate into the backend directory, spin up your python virtual environment, and install your dependencies:cd backend
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
Before proceeding, configure your environmental files and double check your database credentials inside both ingest.py and main.py.Now, launch the offline streaming ingestion script to populate the vector space:python ingest.py
Once ingestion completes, start the real-time asynchronous API engine:uvicorn main:app --reload
3. Frontend Web Dashboard SetupOpen a second terminal window, navigate into the frontend directory, install npm packages, and run the Vite compiler:cd frontend
npm install
npm run dev
Your system is now fully live! Navigate to http://localhost:5173 to query the engine.📊 API Interface ReferenceThe FastAPI orchestrator exposes a strict, type-safe /ask endpoint utilizing Pydantic validation:Request Schema (POST /ask){
  "question": "What is Anarchism",
  "category": "General Knowledge"
}
Response Schema (200 OK){
  "answer": "Anarchism is a political philosophy and movement that is skeptical of all justifications for authority...",
  "sources": [
    {
      "document_title": "Anarchism",
      "content": "Anarchism is a political philosophy and movement that is skeptical of all justifications for authority...",
      "relevance_score": 0.854
    }
  ]
}
