-- Schema for the Enterprise Knowledge Explorer vector store.
-- Applied automatically by the Postgres container (docker-compose.yml),
-- or manually with: psql -U <user> -d <db> -f backend/schema.sql
-- Matches the table described in README.md ("Initialize PostgreSQL").

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    document_title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384),          -- all-MiniLM-L6-v2 output dimension
    category VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Approximate nearest-neighbour index for cosine distance (<=>), used by /ask.
CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

-- Resumable-ingest bookkeeping. One row per pinned source (dataset/config/revision).
-- articles_done / chunks_done only advance in the same transaction as the chunk inserts.
CREATE TABLE IF NOT EXISTS ingest_progress (
    dataset TEXT NOT NULL,
    config TEXT NOT NULL,
    revision TEXT NOT NULL,
    articles_done INTEGER NOT NULL DEFAULT 0,
    chunks_done INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (dataset, config, revision)
);
