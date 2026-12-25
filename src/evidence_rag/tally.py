"""Count one column of a sheet you labelled by hand: each value, its share, a 95% interval.

uv run python -m evidence_rag.tally evals/labels/pilot-labels.csv pass_fail --by sources_had
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_rag.stats import bootstrap_interval


def read_column(rows: list[dict[str, str]], column: str) -> list[str]:
    if rows and column not in rows[0]:
        raise SystemExit(f"No column {column!r}. This sheet has: {', '.join(rows[0])}")
    return [(row[column] or "").strip().lower() for row in rows]


def share_table(values: list[str]) -> list[str]:
    lines = ["| Value | Count | Share (95% interval) |", "|---|---|---|"]
    for value, count in Counter(values).most_common():
        low, high = bootstrap_interval(np.asarray([v == value for v in values], dtype=float))
        lines.append(f"| {value} | {count} | {count / len(values):.0%} ({low:.0%}-{high:.0%}) |")
    return lines


def cross_table(values: list[str], groups: list[str]) -> list[str]:
    columns = [value for value, _ in Counter(values).most_common()]
    counts = Counter(zip(groups, values, strict=True))
    lines = ["| | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for group in sorted(set(groups)):
        lines.append(f"| {group} | " + " | ".join(str(counts[group, c]) for c in columns) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sheet", type=Path)
    parser.add_argument("column")
    parser.add_argument("--by", help="also split the counts by this column")
    args = parser.parse_args()
    with args.sheet.open(newline="", encoding="utf-8-sig") as file:  # Excel adds a BOM
        rows = list(csv.DictReader(file))
    filled = [r for r, value in zip(rows, read_column(rows, args.column), strict=True) if value]
    print(f"{len(filled)} of {len(rows)} rows have a value in {args.column}\n")
    if not filled:
        return
    values = read_column(filled, args.column)
    print("\n".join(share_table(values)))
    if args.by:
        print()
        print("\n".join(cross_table(values, read_column(filled, args.by))))


if __name__ == "__main__":
    main()
