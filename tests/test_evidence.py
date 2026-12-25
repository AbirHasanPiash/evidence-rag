from evidence_rag.corpora import Document, Evidence
from evidence_rag.evidence import Span, covers, evidence_ranks

TEXT = "Intro words here. The gold sentence is exactly this one. Closing words follow."
DOC = Document("d1", "multihop", "T", TEXT)
PDF = Document("p1", "financebench", "P", "page text", pages=((0, 7),))
DOCS = {"d1": DOC, "p1": PDF}
FACT = Evidence("e1", "d1", fact="The gold sentence is exactly this one.")
PAGE = Evidence("e2", "p1", page=7)
START = TEXT.index("The gold")
END = START + len("The gold sentence is exactly this one.")


def span(start: int, end: int, doc_id: str = "d1") -> Span:
    return Span(doc_id, start, end, None, None)


def test_chunk_holding_the_whole_fact_covers_it() -> None:
    assert covers(span(0, len(TEXT)), FACT, DOCS)


def test_chunk_holding_half_the_fact_covers_it() -> None:
    assert covers(span(START, START + (END - START) // 2 + 1), FACT, DOCS)


def test_chunk_holding_a_sliver_does_not_cover_it() -> None:
    assert not covers(span(START, START + 4), FACT, DOCS)


def test_wrong_document_never_covers() -> None:
    assert not covers(span(0, len(TEXT), "other"), FACT, DOCS)


def test_page_evidence() -> None:
    assert covers(Span("p1", 0, 4, 6, 8), PAGE, DOCS)
    assert not covers(Span("p1", 0, 4, 8, 9), PAGE, DOCS)


def test_ranks_keep_the_first_chunk_that_covers_each_fact() -> None:
    miss = span(0, 5)
    hit = span(START, END)
    assert evidence_ranks([miss, hit, hit], (FACT,), DOCS) == {"e1": 2}
