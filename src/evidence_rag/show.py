"""Show one question in full: the evidence it needs, what was retrieved, and the answer.

uv run python -m evidence_rag.show mh-q0295 --run baseline-pilot
"""

import argparse
import json
import textwrap
from pathlib import Path

from evidence_rag.corpora import Document, Question, load_financebench_questions, load_multihop
from evidence_rag.db import connect
from evidence_rag.evidence import Span, covers

CHUNKS = """
    SELECT chunk_id, doc_id, char_start, char_end, page_start, page_end, content
    FROM chunks WHERE chunk_id = ANY(%s)
"""


def read_line(path: Path, qid: str) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        return next((row for line in file if (row := json.loads(line))["qid"] == qid), None)


def describe(
    question: Question,
    documents: dict[str, Document],
    chunks: list[tuple[Span, str]],
    ranks: dict[str, int | None],
    answer: str | None = None,
    full: bool = False,
) -> str:
    """chunks: the sources to print. ranks: where the scorer found each piece of evidence."""

    def name(doc_id: str) -> str:
        document = documents.get(doc_id)
        if document is None:  # a filing: its id already says which one
            return doc_id
        return f"{document.source}, {document.published_at}, {document.title}"

    def where(item_id: str, sources: list[int]) -> str:
        if sources:
            return f"in source {' and '.join(map(str, sources))}"
        text = f"NOT in these {len(chunks)}"
        if item_id in ranks:
            rank = ranks[item_id]
            text += f" (search had it at rank {rank})" if rank else " (nor in search's top 20)"
        return text

    letters = dict(zip("ABCDEFGH", question.evidence, strict=False))
    covered = [
        [letter for letter, item in letters.items() if covers(span, item, documents)]
        for span, _ in chunks
    ]
    lines = [f"{question.qid} ({question.kind})", f"QUESTION  {question.text}"]
    lines += [f"GOLD      {question.answer}", "", "EVIDENCE IT NEEDS"]
    if not letters:
        lines.append("  none exists, so it should decline")
    for letter, item in letters.items():
        sources = [n for n, found in enumerate(covered, start=1) if letter in found]
        lines.append(f"  {letter}  {where(item.evidence_id, sources)}: {name(item.doc_id)}")
        lines.append(f"     {item.fact or f'page {item.page}'}")
    lines += ["", "SOURCES, BEST FIRST"]
    for number, ((span, content), found) in enumerate(zip(chunks, covered, strict=True), start=1):
        page = f", page {span.page_start}" if span.page_start else ""
        mark = f"  <-- has {' and '.join(found)}" if found else ""
        lines.append(f"  [{number}] {name(span.doc_id)}{page}{mark}")
        excerpt = textwrap.fill(textwrap.shorten(content, 220, placeholder=" ..."), 96)
        lines.append(textwrap.indent(content if full else excerpt, "      "))
    if answer is not None:
        lines += ["", f"ANSWER    {answer}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("qid")
    parser.add_argument("--run", default="baseline-dev", help="a folder name inside runs/")
    parser.add_argument("--search", action="store_true", help="the search results, not the answer")
    parser.add_argument("--k", type=int, default=10, help="how many sources to show at most")
    parser.add_argument("--full", action="store_true", help="show whole chunks")
    args = parser.parse_args()

    run = Path("runs") / args.run
    searched = read_line(run / "questions.jsonl", args.qid)
    answered = None if args.search else read_line(run / "answers.jsonl", args.qid)
    row = answered or searched  # with an answer, show exactly the sources the model saw
    if row is None:
        raise SystemExit(f"{args.qid} is not in {run}. Run the scorer or the answer step first.")

    news, multihop = load_multihop()
    questions = {q.qid: q for q in [*multihop, *load_financebench_questions()]}
    wanted = row["chunk_ids"][: args.k]
    found = {r[0]: (Span(*r[1:6]), r[6]) for r in connect().execute(CHUNKS, (wanted,)).fetchall()}
    text = describe(
        questions[args.qid],
        {d.doc_id: d for d in news},
        [found[chunk_id] for chunk_id in wanted],
        searched["ranks"] if searched else {},
        row.get("answer"),
        args.full,
    )
    print(text)


if __name__ == "__main__":
    main()
