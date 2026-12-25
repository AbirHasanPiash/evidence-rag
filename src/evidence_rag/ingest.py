"""Chunk the corpora, embed the chunks and store them in Postgres. Resumes where it stopped.

uv run python -m evidence_rag.ingest --corpus multihop
uv run python -m evidence_rag.ingest --corpus financebench
"""

import argparse
import time

from evidence_rag.chunking import chunk_words
from evidence_rag.corpora import Document, load_financebench_documents, load_multihop
from evidence_rag.db import connect
from evidence_rag.embed import Embedder

BATCH = 256


def chunk_rows(document: Document, index_name: str, size: int, overlap: int) -> list[dict]:
    rows = []
    for number, chunk in enumerate(chunk_words(document.text, size, overlap)):
        rows.append(
            {
                "index_name": index_name,
                "doc_id": document.doc_id,
                "corpus": document.corpus,
                "chunk_no": number,
                "char_start": chunk.start,
                "char_end": chunk.end,
                "page_start": document.page_at(chunk.start),
                "page_end": document.page_at(max(chunk.start, chunk.end - 1)),
                "section": document.section_at(chunk.start),
                "content": chunk.text,
            }
        )
    return rows


INSERT_DOCUMENT = """
    INSERT INTO documents (doc_id, corpus, title, source, url, published_at)
    VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (doc_id) DO NOTHING
"""
INSERT_CHUNK = """
    INSERT INTO chunks (index_name, doc_id, corpus, chunk_no, char_start, char_end,
                        page_start, page_end, section, content, embedding)
    VALUES (%(index_name)s, %(doc_id)s, %(corpus)s, %(chunk_no)s, %(char_start)s, %(char_end)s,
            %(page_start)s, %(page_end)s, %(section)s, %(content)s, %(embedding)s)
    ON CONFLICT (index_name, doc_id, chunk_no) DO NOTHING
"""


def ingest(documents: list[Document], index_name: str, size: int, overlap: int) -> None:
    connection = connect()
    done = {
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT doc_id FROM chunks WHERE index_name = %s", (index_name,)
        )
    }
    todo = [document for document in documents if document.doc_id not in done]
    print(f"{len(documents)} documents, {len(todo)} to embed for index {index_name}")
    if not todo:
        return
    embedder = Embedder()
    started = time.perf_counter()
    total = 0
    batch: list[dict] = []

    def flush() -> None:
        nonlocal total, batch
        if not batch:
            return
        vectors = embedder.documents([row["content"] for row in batch])
        for row, vector in zip(batch, vectors, strict=True):
            row["embedding"] = vector
        with connection.cursor() as cursor:
            cursor.executemany(INSERT_CHUNK, batch)
        total += len(batch)
        rate = total / (time.perf_counter() - started)
        print(f"  {total} chunks stored ({rate:.1f} chunks/s)", flush=True)
        batch = []

    for document in todo:
        connection.execute(
            INSERT_DOCUMENT,
            (
                document.doc_id,
                document.corpus,
                document.title,
                document.source,
                document.url,
                document.published_at,
            ),
        )
        batch.extend(chunk_rows(document, index_name, size, overlap))
        if len(batch) >= BATCH:
            flush()
    flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", choices=["multihop", "financebench"], required=True)
    parser.add_argument("--index", default="fixed200-qwen06")
    parser.add_argument("--size", type=int, default=200, help="chunk size in words")
    parser.add_argument("--overlap", type=int, default=20, help="overlap in words")
    args = parser.parse_args()
    documents = load_multihop()[0] if args.corpus == "multihop" else load_financebench_documents()
    ingest(documents, args.index, args.size, args.overlap)


if __name__ == "__main__":
    main()
