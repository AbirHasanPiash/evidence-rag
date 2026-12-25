"""Decide which gold evidence a retrieved chunk covers.

Relevance is judged per piece of evidence, not per chunk. With overlapping chunks one sentence
can sit in two chunks, and retrieving either is enough. Counting chunks would punish overlap.
"""

from dataclasses import dataclass

from evidence_rag.corpora import Document, Evidence

MIN_FACT_COVERAGE = 0.5  # a chunk covers a fact if it holds at least half of the fact's characters


@dataclass(frozen=True)
class Span:
    doc_id: str
    start: int
    end: int
    page_start: int | None
    page_end: int | None


def fact_span(document: Document, fact: str) -> tuple[int, int] | None:
    start = document.text.find(fact)
    return None if start < 0 else (start, start + len(fact))


def covers(span: Span, evidence: Evidence, documents: dict[str, Document]) -> bool:
    if span.doc_id != evidence.doc_id:
        return False
    if evidence.page is not None:
        return span.page_start is not None and span.page_start <= evidence.page <= span.page_end
    located = fact_span(documents[evidence.doc_id], evidence.fact or "")
    if located is None:
        return False
    overlap = min(span.end, located[1]) - max(span.start, located[0])
    return overlap >= MIN_FACT_COVERAGE * (located[1] - located[0])


def evidence_ranks(
    hits: list[Span], evidence: tuple[Evidence, ...], documents: dict[str, Document]
) -> dict[str, int]:
    """For each piece of evidence found, the 1-based rank of the first chunk that covers it."""
    ranks: dict[str, int] = {}
    for rank, hit in enumerate(hits, start=1):
        for item in evidence:
            if item.evidence_id not in ranks and covers(hit, item, documents):
                ranks[item.evidence_id] = rank
    return ranks
