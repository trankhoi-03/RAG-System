import argparse
import os
import sys
import time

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

# Pinned data source. Changing any of these starts a separately tracked ingest.
DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.en"
DATASET_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# 4. Text Chunking Configuration
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

# 5. Batch Processing Setup
BATCH_SIZE = 250
category_tag = "General Knowledge"

PROGRESS_DDL = """
CREATE TABLE IF NOT EXISTS ingest_progress (
    dataset TEXT NOT NULL,
    config TEXT NOT NULL,
    revision TEXT NOT NULL,
    articles_done INTEGER NOT NULL DEFAULT 0,
    chunks_done INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (dataset, config, revision)
);
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ingest Wikipedia articles into the document_chunks table (resumable)."
    )
    parser.add_argument(
        "--limit", type=int, default=1000,
        help="Total number of articles to ingest from the start of the dataset (default: 1000)."
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="TRUNCATE document_chunks and ingest_progress before ingesting. Without this flag, "
             "an interrupted ingest of the same dataset revision resumes; a non-empty table "
             "with no matching progress record aborts."
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def get_progress(cur):
    cur.execute(
        "SELECT articles_done, chunks_done FROM ingest_progress "
        "WHERE dataset = %s AND config = %s AND revision = %s",
        (DATASET_NAME, DATASET_CONFIG, DATASET_REVISION)
    )
    return cur.fetchone()


def set_progress(cur, articles_done, chunks_done):
    cur.execute(
        """
        INSERT INTO ingest_progress (dataset, config, revision, articles_done, chunks_done, updated_at)
        VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
        ON CONFLICT (dataset, config, revision) DO UPDATE SET
            articles_done = EXCLUDED.articles_done,
            chunks_done = EXCLUDED.chunks_done,
            updated_at = EXCLUDED.updated_at
        """,
        (DATASET_NAME, DATASET_CONFIG, DATASET_REVISION, articles_done, chunks_done)
    )


def flush_batch(conn, cur, model, records, articles_done, chunks_done):
    """Embed and insert buffered chunks, then advance progress, in one transaction."""
    inserted = 0
    if records:
        # Encode the entire batch simultaneously (Massive speedup)
        embeddings = model.encode([rec[1] for rec in records]).tolist()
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
        inserted = len(final_batch)
    set_progress(cur, articles_done, chunks_done + inserted)
    conn.commit()
    return inserted


def main():
    args = parse_args()

    conn = None
    cur = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()

        cur.execute("SELECT current_database()")
        print(f"Target database: {cur.fetchone()[0]}")
        print(f"Source: {DATASET_NAME} {DATASET_CONFIG} @ {DATASET_REVISION}")

        cur.execute("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS category VARCHAR(50);")
        cur.execute(PROGRESS_DDL)
        conn.commit()

        cur.execute("SELECT COUNT(*) FROM document_chunks;")
        existing_rows = cur.fetchone()[0]
        progress = get_progress(cur)

        if args.reset:
            cur.execute("TRUNCATE document_chunks, ingest_progress;")
            conn.commit()
            print(f"--reset: truncated document_chunks ({existing_rows} rows removed).")
            start_articles, start_chunks = 0, 0
        elif existing_rows == 0:
            start_articles, start_chunks = 0, 0
        elif progress is None:
            print(
                f"Aborting: document_chunks already contains {existing_rows} rows, but there is no "
                "ingest_progress record for this dataset revision. Appending would create duplicates. "
                "Re-run with --reset to start clean."
            )
            return 1
        else:
            start_articles, start_chunks = progress
            if start_chunks != existing_rows:
                print(
                    f"Aborting: progress record says {start_chunks} chunks but document_chunks has "
                    f"{existing_rows} rows. Re-run with --reset to start clean."
                )
                return 1
            if start_articles >= args.limit:
                print(f"Already complete: {start_articles} articles ingested. Use --reset to re-ingest.")
                return 0
            print(f"Resuming: {start_articles} articles / {start_chunks} chunks already committed.")

        if existing_rows == 0 or args.reset:
            set_progress(cur, 0, 0)
            conn.commit()

        # 2. Initialize the Embedding Model
        print("Loading embedding model...")
        model = SentenceTransformer(EMBEDDING_MODEL)
        embedding_dim = model.get_sentence_embedding_dimension()
        print(f"Embedding model: {EMBEDDING_MODEL} (dim {embedding_dim})")

        # 3. Stream Dataset from Hugging Face (parquet-based, pinned revision)
        print("Streaming Wikipedia dataset...")
        wiki_stream = load_dataset(
            DATASET_NAME,
            DATASET_CONFIG,
            split="train",
            streaming=True,
            revision=DATASET_REVISION,
        )
        remaining = args.limit - start_articles
        articles = wiki_stream.skip(start_articles).take(remaining) if start_articles else wiki_stream.take(remaining)

        print(f"Starting batch ingestion: articles {start_articles + 1}..{args.limit}")
        t0 = time.time()
        articles_done = start_articles
        chunks_done = start_chunks
        inserted_this_run = 0
        records_to_process = []

        for article in articles:
            for chunk in text_splitter.split_text(article['text']):
                # Store the raw text data first
                records_to_process.append((article['title'], chunk, category_tag))
            articles_done += 1

            # Flush only at article boundaries so progress never points mid-article.
            if len(records_to_process) >= BATCH_SIZE:
                n = flush_batch(conn, cur, model, records_to_process, articles_done, chunks_done)
                chunks_done += n
                inserted_this_run += n
                records_to_process = []
                elapsed = time.time() - t0
                print(
                    f"articles {articles_done}/{args.limit} | chunks {chunks_done} | "
                    f"{inserted_this_run / elapsed:.1f} chunks/s | elapsed {elapsed:.0f}s"
                )

        # Final flush (also records the last article count, even if no chunks are pending).
        n = flush_batch(conn, cur, model, records_to_process, articles_done, chunks_done)
        chunks_done += n
        inserted_this_run += n

        elapsed = time.time() - t0
        rate = inserted_this_run / elapsed if elapsed > 0 else 0.0
        print(
            f"Ingestion completed: {articles_done} articles, {chunks_done} chunks total "
            f"({inserted_this_run} this run) in {elapsed:.1f}s ({rate:.1f} chunks/s)."
        )
        return 0

    except Exception as e:
        if conn is not None:
            conn.rollback()
        print(f"An error occurred: {e}")
        return 1
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    sys.exit(main())
