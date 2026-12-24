-- Run once by evidence_rag.db.connect(). Safe to run again.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id       text PRIMARY KEY,
    corpus       text NOT NULL,
    title        text NOT NULL,
    source       text,
    url          text,
    published_at text
);

-- index_name is one chunking + embedding recipe, for example 'fixed200-qwen06'.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    index_name text NOT NULL,
    doc_id     text NOT NULL REFERENCES documents ON DELETE CASCADE,
    corpus     text NOT NULL,
    chunk_no   integer NOT NULL,
    char_start integer NOT NULL,
    char_end   integer NOT NULL,
    page_start integer,
    page_end   integer,
    section    text,
    content    text NOT NULL,
    embedding  vector(1024) NOT NULL,
    UNIQUE (index_name, doc_id, chunk_no)
);

CREATE INDEX IF NOT EXISTS chunks_filter_idx ON chunks (index_name, corpus);
