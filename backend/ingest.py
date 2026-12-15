import argparse
import os
import sys

import psycopg2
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

# 4. Text Chunking Configuration
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

# 5. Batch Processing Setup
BATCH_SIZE = 250
category_tag = "General Knowledge"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ingest Wikipedia articles into the document_chunks table."
    )
    parser.add_argument(
        "--limit", type=int, default=1000,
        help="Number of Wikipedia articles to ingest (default: 1000)."
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="TRUNCATE document_chunks before ingesting. Without this flag, "
             "ingestion aborts if the table already contains rows."
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def insert_batch(cur, model, records):
    # Encode the entire batch simultaneously (Massive speedup)
    texts_to_embed = [rec[1] for rec in records]
    embeddings = model.encode(texts_to_embed).tolist()

    # Combine the original data with the new embeddings
    final_batch = [
        (rec[0], rec[1], emb, rec[2])
        for rec, emb in zip(records, embeddings)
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
    return len(final_batch)


def main():
    args = parse_args()

    conn = None
    cur = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()

        cur.execute("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS category VARCHAR(50);")
        conn.commit()

        # Refuse to append to a populated table unless the user explicitly resets it.
        cur.execute("SELECT COUNT(*) FROM document_chunks;")
        existing_rows = cur.fetchone()[0]
        if existing_rows and not args.reset:
            print(
                f"Aborting: document_chunks already contains {existing_rows} rows. "
                "Re-run with --reset to truncate the table first, "
                "or leave it as is. Appending would create duplicate chunks."
            )
            return 1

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
        wiki_data = wiki_stream.take(args.limit)

        if args.reset:
            cur.execute("TRUNCATE document_chunks;")
            conn.commit()
            print(f"Truncated document_chunks ({existing_rows} rows removed).")

        print(f"Starting batch ingestion of up to {args.limit} articles...")
        records_to_process = []
        total_inserted = 0

        for article in wiki_data:
            title = article['title']
            text = article['text']

            chunks = text_splitter.split_text(text)

            for chunk in chunks:
                # Store the raw text data first
                records_to_process.append((title, chunk, category_tag))

                if len(records_to_process) >= BATCH_SIZE:
                    print(f"Embedding batch of {BATCH_SIZE} chunks...")
                    total_inserted += insert_batch(cur, model, records_to_process)
                    conn.commit()
                    print(f"Total chunks inserted so far: {total_inserted}")
                    records_to_process = []

        if records_to_process:
            total_inserted += insert_batch(cur, model, records_to_process)
            conn.commit()

        print(f"Ingestion pipeline completed successfully! Total chunks indexed: {total_inserted}")
        return 0

    except Exception as e:
        print(f"An error occurred: {e}")
        return 1
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    sys.exit(main())
