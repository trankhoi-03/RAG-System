import psycopg2
from psycopg2.extras import execute_values
from datasets import load_dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# 1. Configuration Constants
DB_CONFIG = {
    "dbname": "rag_system",
    "user": "postgres",
    "password": "G27k04oi03",
    "host": "localhost",
    "port": "5433"
}

# 2. Initialize the Embedding Model
print("Loading embedding model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


# 3. Stream Dataset from Hugging Face
# streaming=True prevents the 20GB download by reading row-by-row over the network
print("Streaming Wikipedia dataset...")
wiki_stream = load_dataset(
    "wikipedia", 
    "20220301.en", 
    split="train", 
    streaming=True, 
    trust_remote_code=True
)

# We use .take(1000) on the stream to grab exactly 1000 articles without downloading the rest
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

    # The loop will now fetch data on-the-fly from the stream
    for article in wiki_data:
        title = article['title']
        text = article['text']
        
        chunks = text_splitter.split_text(text)
        
        for chunk in chunks:
            # Store the raw text data first
            records_to_process.append((title, chunk, category_tag))
            
            # When we hit our batch size limit, process and insert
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

    # Handle the "tail" - any remaining records that didn't fill the final batch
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