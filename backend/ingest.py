import psycopg2
import os
from dotenv import load_dotenv
from psycopg2.extras import execute_values
from datasets import load_dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

# 1. Configuration Constants
DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "rag_db"),
    "user": os.getenv("DB_USER", "rag_user"),
    "password": os.getenv("DB_PASSWORD", "rag_password"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5433")
}

# 2. Initialize the Embedding Model
print("Loading embedding model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


# 3. Stream Dataset from Hugging Face
print("Streaming Wikipedia dataset...")
wiki_stream = load_dataset(
    "wikipedia", 
    "20220301.en", 
    split="train", 
    streaming=True, 
    trust_remote_code=True
)

wiki_data = wiki_stream.take(1000)

# 4. Text Chunking Configuration
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

# 5. Batch Processing Setup
BATCH_SIZE = 250  
records_to_process = []
category_tag = "General Knowledge"

try:
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    cur.execute("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS category VARCHAR(50);")
    conn.commit()

    print("Starting batch ingestion...")
    total_inserted = 0

    for article in wiki_data:
        title = article['title']
        text = article['text']
        
        chunks = text_splitter.split_text(text)
        
        for chunk in chunks:
            # Store the raw text data first
            records_to_process.append((title, chunk, category_tag))
            
            if len(records_to_process) >= BATCH_SIZE:
                # Extract just the text chunks for bulk embedding
                texts_to_embed = [rec[1] for rec in records_to_process]
                
                # Encode the entire batch simultaneously (Massive speedup)
                print(f"Embedding batch of {BATCH_SIZE} chunks...")
                embeddings = model.encode(texts_to_embed).tolist()
                
                # Combine the original data with the new embeddings
                final_batch = [
                    (rec[0], rec[1], emb, rec[2]) 
                    for rec, emb in zip(records_to_process, embeddings)
                ]
                
                # Bulk insert into PostgreSQL using execute_values
                execute_values(
                    cur,
                    """
                    INSERT INTO document_chunks (document_title, content, embedding, category)
                    VALUES %s
                    """,
                    final_batch
                )
                conn.commit()
                total_inserted += len(final_batch)
                print(f"Total chunks inserted so far: {total_inserted}")
                
                # Reset the batch list
                records_to_process = []

    if records_to_process:
        texts_to_embed = [rec[1] for rec in records_to_process]
        embeddings = model.encode(texts_to_embed).tolist()
        final_batch = [
            (rec[0], rec[1], emb, rec[2]) 
            for rec, emb in zip(records_to_process, embeddings)
        ]
        execute_values(
            cur,
            """
            INSERT INTO document_chunks (document_title, content, embedding, category)
            VALUES %s
            """,
            final_batch
        )
        conn.commit()
        total_inserted += len(final_batch)

    print(f"Ingestion pipeline completed successfully! Total chunks indexed: {total_inserted}")

except Exception as e:
    print(f"An error occurred: {e}")
finally:
    if 'cur' in locals(): cur.close()
    if 'conn' in locals(): conn.close()