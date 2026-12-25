"""Compare two scored runs question by question: how big is the difference, and how sure is it?

uv run python -m evidence_rag.compare no-prompt-dev baseline-dev --only financebench
"""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence_rag.stats import bootstrap_interval


def read_run(name: str) -> dict[str, dict]:
    path = Path("runs") / name / "questions.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Score that version first.")
    with path.open(encoding="utf-8") as file:
        return {row["qid"]: row for row in map(json.loads, file)}


def recall(row: dict, k: int) -> float:
    """The share of this question's evidence that was in the top k."""
    ranks = row["ranks"].values()
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def report(old_name: str, old: np.ndarray, new_name: str, new: np.ndarray) -> str:
    gain = new - old  # one number per question, so what both versions find hard cancels out
    lines = []
    for label, values, sign in [
        (old_name, old, ""),
        (new_name, new, ""),
        ("difference", gain, "+"),
    ]:
        low, high = bootstrap_interval(values)
        mean = f"{values.mean():{sign}.3f}"
        lines.append(f"{label:16}{mean:>6}  ({low:{sign}.3f} to {high:{sign}.3f})")
    better, worse = int((gain > 0).sum()), int((gain < 0).sum())
    lines.append(f"better on {better}, worse on {worse}, the same on {len(gain) - better - worse}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old", help="a folder name inside runs/")
    parser.add_argument("new", help="another one, scored on the same set")
    parser.add_argument("--only", help="one corpus or one question type; choose it before you run")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    old, new = read_run(args.old), read_run(args.new)
    if old.keys() != new.keys():
        raise SystemExit("These runs have different questions. Score both on the same set.")
    chosen = [q for q, row in old.items() if args.only in (None, row["corpus"], row["kind"])]
    if not chosen:
        raise SystemExit(f"No question has the corpus or type {args.only!r}.")
    print(f"recall@{args.k} on {len(chosen)} questions, with 95% intervals")
    before = np.array([recall(old[q], args.k) for q in chosen])
    after = np.array([recall(new[q], args.k) for q in chosen])
    print(report(args.old, before, args.new, after))


if __name__ == "__main__":
    main()
