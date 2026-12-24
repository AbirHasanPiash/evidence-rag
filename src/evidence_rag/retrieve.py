"""Dense retrieval: the k chunks nearest to the question, by cosine distance."""

from dataclasses import dataclass

import numpy as np
import psycopg

from evidence_rag.evidence import Span

SEARCH = """
    SELECT chunk_id, doc_id, char_start, char_end, page_start, page_end, section, content,
           1 - (embedding <=> %(query)s) AS similarity
    FROM chunks
    WHERE index_name = %(index)s AND corpus = %(corpus)s
    ORDER BY embedding <=> %(query)s
    LIMIT %(k)s
"""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    span: Span
    section: str | None
    content: str
    similarity: float


def dense_search(
    connection: psycopg.Connection, query: np.ndarray, corpus: str, index_name: str, k: int
) -> list[Hit]:
    rows = connection.execute(
        SEARCH, {"query": query, "index": index_name, "corpus": corpus, "k": k}
    ).fetchall()
    return [
        Hit(
            chunk_id=row[0],
            span=Span(row[1], row[2], row[3], row[4], row[5]),
            section=row[6],
            content=row[7],
            similarity=float(row[8]),
        )
        for row in rows
    ]
