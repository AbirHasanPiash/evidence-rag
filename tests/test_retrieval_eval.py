import csv

import pytest

from evidence_rag.corpora import Document, Evidence, Question
from evidence_rag.evidence import Span, evidence_ranks
from evidence_rag.retrieval_eval import summarise, to_run_row, write_failures
from evidence_rag.retrieve import Hit

DOCS = {"doc": Document("doc", "financebench", "A filing", "")}


def make_row(evidence_pages: list[int], hit_pages: list[int]) -> dict:
    evidence = tuple(Evidence(f"p{page}", "doc", page=page) for page in evidence_pages)
    question = Question(f"q{evidence_pages}", "financebench", "kind", "Question?", "gold", evidence)
    hits = [
        Hit(n, Span("doc", 0, 1, page, page), None, "text", 1 / n)
        for n, page in enumerate(hit_pages, start=1)
    ]
    ranks = evidence_ranks([h.span for h in hits], evidence, DOCS)
    return {
        "question": question,
        "hits": hits,
        "ranks": ranks,
        "run": to_run_row(hits, question, DOCS),
    }


def test_the_example_worked_out_by_hand() -> None:
    row = make_row(evidence_pages=[2, 7], hit_pages=list(range(1, 11)))
    assert row["ranks"] == {"p2": 2, "p7": 7}
    result = summarise([row])
    assert result["recall@5"] == 0.5
    assert result["recall@10"] == 1.0
    assert result["mrr"] == 0.5
    assert result["ndcg@10"] == pytest.approx(0.591, abs=0.001)
    assert result["all_evidence@5"] == 0.0
    assert result["all_evidence@10"] == 1.0


def test_two_chunks_with_the_same_evidence_count_once() -> None:
    row = make_row(evidence_pages=[2], hit_pages=[2, 2, 5])
    assert row["run"] == {"p2": 3.0, "chunk-2": 2.0, "chunk-3": 1.0}
    assert summarise([row])["recall@5"] == 1.0


def test_the_failure_sheet_lists_only_questions_that_missed_evidence(tmp_path) -> None:
    complete = make_row(evidence_pages=[1], hit_pages=[1, 2])
    partial = make_row(evidence_pages=[1, 99], hit_pages=[1, 2])
    write_failures([complete, partial], DOCS, tmp_path / "failures.csv")
    with (tmp_path / "failures.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["found"] for row in rows] == ["1 of 2"]
    assert rows[0]["missing_evidence"] == "doc: page 99"
    assert rows[0]["open_code"] == ""
