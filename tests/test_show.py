from evidence_rag.corpora import Document, Evidence, Question
from evidence_rag.evidence import Span
from evidence_rag.show import describe

TEXT = "The sky was red. Nothing else happened."
DOCS = {"d1": Document("d1", "multihop", "A title", TEXT, "The Verge", published_at="2023-10-01")}
EVIDENCE = (Evidence("e0", "d1", fact="The sky was red."), Evidence("e1", "FILING_2022", page=9))
QUESTION = Question("q1", "multihop", "kind", "What colour was the sky?", "Red", EVIDENCE)
CHUNKS = [(Span("d1", 17, 39, None, None), "Nothing"), (Span("d1", 0, 16, None, None), "Sky")]


def test_it_marks_which_source_holds_which_evidence() -> None:
    text = describe(QUESTION, DOCS, CHUNKS, {"e0": 2, "e1": 7}, answer="Red [2]")
    assert "A  in source 2: The Verge, 2023-10-01, A title" in text
    assert "B  NOT in these 2 (search had it at rank 7): FILING_2022" in text
    assert "[2] The Verge, 2023-10-01, A title  <-- has A" in text
    assert text.endswith("ANSWER    Red [2]")


def test_a_question_without_evidence_should_be_declined() -> None:
    question = Question("q2", "multihop", "null_query", "Who?", "Insufficient information.", ())
    assert "none exists, so it should decline" in describe(question, DOCS, CHUNKS, {})
