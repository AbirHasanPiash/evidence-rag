"""Score retrieval on an eval set. It calls no model API, so running it costs nothing.

uv run python -m evidence_rag.retrieval_eval --set dev --name baseline
"""

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)  # ranx has old escape sequences

from numba.core.errors import NumbaTypeSafetyWarning  # noqa: E402
from ranx import Qrels, Run, evaluate  # noqa: E402

from evidence_rag.corpora import (  # noqa: E402
    Document,
    Question,
    load_financebench_documents,
    load_financebench_questions,
    load_multihop,
)
from evidence_rag.db import connect  # noqa: E402
from evidence_rag.embed import Embedder  # noqa: E402
from evidence_rag.eval_sets import OUT  # noqa: E402
from evidence_rag.evidence import covers, evidence_ranks  # noqa: E402
from evidence_rag.retrieve import Hit, dense_search  # noqa: E402
from evidence_rag.stats import bootstrap_interval  # noqa: E402

warnings.filterwarnings("ignore", category=NumbaTypeSafetyWarning)

RANX_METRICS = ["recall@5", "recall@10", "mrr", "ndcg@10"]
CUTOFFS = (5, 10)  # answer.py shows the model 5 chunks; 10 leaves room for December's reranker


def load_all() -> tuple[dict[str, Question], dict[str, Document]]:
    news, multihop = load_multihop()
    questions = {q.qid: q for q in [*multihop, *load_financebench_questions()]}
    documents = {d.doc_id: d for d in [*news, *load_financebench_documents()]}
    return questions, documents


def to_run_row(hits: list[Hit], question: Question, documents: dict[str, Document]) -> dict:
    """Replace each chunk by the evidence it covers, so overlapping chunks count only once."""
    row: dict[str, float] = {}
    seen: set[str] = set()
    for rank, hit in enumerate(hits, start=1):
        score = float(len(hits) - rank + 1)
        covered = [
            e.evidence_id
            for e in question.evidence
            if e.evidence_id not in seen and covers(hit.span, e, documents)
        ]
        seen.update(covered)
        for evidence_id in covered or [f"chunk-{hit.chunk_id}"]:
            row[evidence_id] = score
    return row or {"no-results": 0.0}


def search_all(
    chosen: list[Question], documents: dict[str, Document], index_name: str, k: int
) -> list[dict]:
    """Search for every question, and note the rank at which each piece of evidence turned up."""
    connection = connect()
    vectors = Embedder().queries([q.text for q in chosen])
    rows = []
    for question, vector in zip(chosen, vectors, strict=True):
        hits = dense_search(connection, vector, question.corpus, index_name, k)
        rows.append(
            {
                "question": question,
                "hits": hits,
                "ranks": evidence_ranks([h.span for h in hits], question.evidence, documents),
                "run": to_run_row(hits, question, documents),
            }
        )
    return rows


def has_all_evidence(row: dict, k: int) -> bool:
    ranks = row["ranks"].values()
    return len(ranks) == len(row["question"].evidence) and max(ranks) <= k


def summarise(rows: list[dict]) -> dict:
    """The mean of each metric over these questions, with its 95% interval."""
    qrels = Qrels(
        {r["question"].qid: {e.evidence_id: 1 for e in r["question"].evidence} for r in rows}
    )
    run = Run({r["question"].qid: r["run"] for r in rows})
    per_question = dict(evaluate(qrels, run, RANX_METRICS, return_mean=False))
    for k in CUTOFFS:
        per_question[f"all_evidence@{k}"] = [has_all_evidence(r, k) for r in rows]
    summary: dict = {"n": len(rows)}
    for metric, values in per_question.items():
        scores = np.asarray(values, dtype=float)
        summary[metric] = float(scores.mean())
        summary[f"{metric}_ci"] = bootstrap_interval(scores)
    return summary


def score(ids: list[str], name: str, index_name: str, k: int = 20) -> dict[str, dict]:
    questions, documents = load_all()
    chosen = [questions[qid] for qid in ids if questions[qid].evidence]  # null questions have none
    rows = search_all(chosen, documents, index_name, k)
    groups: dict[str, list[dict]] = {"all": rows}
    for row in rows:
        question = row["question"]
        groups.setdefault(question.corpus, []).append(row)
        groups.setdefault(f"{question.corpus}/{question.kind}", []).append(row)
    summary = {label: summarise(group) for label, group in sorted(groups.items())}

    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    write_questions(rows, out / "questions.jsonl")
    write_failures(rows, documents, out / "failures.csv")
    print_table(summary)
    return summary


def write_questions(rows: list[dict], path: Path) -> None:
    """One line per question. compare.py and show.py read it."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            line = {
                "qid": row["question"].qid,
                "corpus": row["question"].corpus,
                "kind": row["question"].kind,
                "ranks": {
                    e.evidence_id: row["ranks"].get(e.evidence_id)  # None: not in the top k
                    for e in row["question"].evidence
                },
                "chunk_ids": [hit.chunk_id for hit in row["hits"]],
            }
            file.write(json.dumps(line) + "\n")


def write_failures(rows: list[dict], documents: dict[str, Document], path: Path) -> None:
    """One line per question that missed evidence. Copy the file before you write notes in it."""

    def label(doc_id: str) -> str:
        return documents[doc_id].source or doc_id

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "qid",
                "kind",
                "question",
                "found",
                "missing_evidence",
                "top1",
                "top2",
                "open_code",
                "axial_code",
            ]
        )
        for row in rows:
            question: Question = row["question"]
            top_ten = {eid for eid, rank in row["ranks"].items() if rank <= 10}
            missing = [e for e in question.evidence if e.evidence_id not in top_ten]
            if not missing:
                continue
            found = f"{len(top_ten)} of {len(question.evidence)}"
            described = " || ".join(
                f"{label(e.doc_id)}: {e.fact or f'page {e.page}'}" for e in missing
            )
            snippets = [
                f"{label(hit.span.doc_id)}: {hit.content[:300]}".replace("\n", " ")
                for hit in row["hits"][:2]
            ]
            writer.writerow(
                [question.qid, question.kind, question.text, found, described, *snippets, "", ""]
            )


def print_table(summary: dict[str, dict]) -> None:
    def cell(values: dict, metric: str) -> str:
        low, high = values[f"{metric}_ci"]
        return f"{values[metric]:.3f} ({low:.2f}-{high:.2f})"

    columns = [*RANX_METRICS, *(f"all_evidence@{k}" for k in CUTOFFS)]
    print("| Subset | n | " + " | ".join(columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for label, values in summary.items():
        cells = " | ".join(cell(values, metric) for metric in columns)
        print(f"| {label} | {values['n']} | {cells} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=["pilot", "dev", "test"], default="dev")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--index", default="fixed200-qwen06")
    args = parser.parse_args()
    sets = json.loads(OUT.read_text(encoding="utf-8"))
    score(sets[args.set], f"{args.name}-{args.set}", args.index)


if __name__ == "__main__":
    main()
