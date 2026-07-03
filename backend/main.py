import os
import psycopg2
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI

load_dotenv()  # Load environment variables from .env file

# 1. Configuration & Global Variables
DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT")
}

LLM_API_KEY = os.getenv("GROQ_API_KEY")
client = OpenAI(
    api_key=LLM_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

app = FastAPI(title="Enterprise RAG API", version="1.0")

# Add this CORS configuration block
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model = None
reranker_model = None

# ---------------------------------------------------------
# 2. Pydantic Models for Data Validation
# ---------------------------------------------------------
class QueryRequest(BaseModel):
    question: str
    category: Optional[str] = None # NEW: Allows the frontend to specify a domain
    
class SourceChunk(BaseModel):
    document_title: str
    content: str
    relevance_score: float 
    
class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]

# ---------------------------------------------------------
# 3. Application Startup
# ---------------------------------------------------------
@app.on_event("startup")
async def load_models():
    global embedding_model, reranker_model
    print("Loading models (this may take a moment)...")
    embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    reranker_model = CrossEncoder("mixedbread-ai/mxbai-rerank-xsmall-v1")
    print("Models loaded successfully.")

# ---------------------------------------------------------
# 4. The Core RAG Endpoint
# ---------------------------------------------------------
@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        # Step A: Convert user question to vector
        query_vector = embedding_model.encode(request.question).tolist()
        
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Step B: Dynamic SQL based on Metadata Routing
        # We increase LIMIT to 15 to give the reranker plenty of options after the hard filter
        if request.category and request.category.strip() != "":
            cur.execute(
                """
                SELECT document_title, content 
                FROM document_chunks 
                WHERE category = %s
                ORDER BY embedding <=> %s::vector 
                LIMIT 15; 
                """,
                (request.category, str(query_vector)) # <--- Add str() here
            )
        else:
            cur.execute(
                """
                SELECT document_title, content 
                FROM document_chunks 
                ORDER BY embedding <=> %s::vector 
                LIMIT 15; 
                """,
                (str(query_vector),) # <--- Add str() here
            )
            
        initial_results = cur.fetchall()
        cur.close()
        conn.close()
        
        if not initial_results:
            return QueryResponse(answer="I could not find relevant information in the specified category.", sources=[])
            
        # Step C: Cross-Encoder Reranking
        sentence_pairs = [[request.question, row[1]] for row in initial_results]
        scores = reranker_model.predict(sentence_pairs)
        
        scored_results = []
        for i in range(len(initial_results)):
            scored_results.append({
                "title": initial_results[i][0],
                "content": initial_results[i][1],
                "score": float(scores[i])
            })
            
        scored_results.sort(key=lambda x: x["score"], reverse=True)
        
        # Keep top 3 that pass a baseline threshold
        RELEVANCE_THRESHOLD = 0.0 
        final_chunks = [res for res in scored_results if res["score"] > RELEVANCE_THRESHOLD][:3]
        
        if not final_chunks:
            return QueryResponse(
                answer="Retrieved documents did not meet the relevance threshold.",
                sources=[]
            )

        sources = [
            SourceChunk(
                document_title=chunk["title"], 
                content=chunk["content"],
                relevance_score=round(chunk["score"], 3)
            ) for chunk in final_chunks
        ]
        
        # Step D: Assemble Context and Call LLM
        context_string = "\n\n".join([f"Source ({s.document_title}):\n{s.content}" for s in sources])
        
        system_prompt = (
            "You are a helpful corporate assistant. Answer the user's question using ONLY "
            "the provided Context below. If the Context doesn't contain the answer, "
            "state exactly: 'I don't have enough information to answer that.' Do not guess."
            f"\n\nContext:\n{context_string}"
        )
        
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.question}
            ],
            temperature=0.0 
        )
        
        final_answer = completion.choices[0].message.content
        
        return QueryResponse(
            answer=final_answer,
            sources=sources
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))