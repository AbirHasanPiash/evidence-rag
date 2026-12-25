"""Pick the eval questions once, with a fixed seed, and freeze the choice in git.

uv run python -m evidence_rag.eval_sets

Only question IDs are written, so no benchmark text enters the repo. FinanceBench is
non-commercial, and evals/README.md says to link to such data and keep it out of git.
"""

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from evidence_rag.corpora import Question, load_financebench_questions, load_multihop

OUT = Path("evals/data/eval_sets.json")
SEED = 20261115
MULTIHOP_PER_KIND = 100  # 4 kinds, 400 questions; null_query tests abstention
DEV_SHARE = 0.25  # the part you may read and tune on; the rest stays unseen until the end


def by_kind(questions: Sequence[Question]) -> dict[str, list[Question]]:
    groups: dict[str, list[Question]] = defaultdict(list)
    for question in questions:
        groups[question.kind].append(question)
    return dict(sorted(groups.items()))


def split_kind(items: list[Question], rng: random.Random) -> tuple[list[str], list[str]]:
    shuffled = sorted(items, key=lambda q: q.qid)
    rng.shuffle(shuffled)
    cut = round(len(shuffled) * DEV_SHARE)
    return [q.qid for q in shuffled[:cut]], [q.qid for q in shuffled[cut:]]


def build_sets(multihop: list[Question], financebench: list[Question]) -> dict[str, list[str]]:
    rng = random.Random(SEED)
    dev: list[str] = []
    test: list[str] = []
    pilot: list[str] = []
    for items in by_kind(multihop).values():
        chosen = rng.sample(sorted(items, key=lambda q: q.qid), MULTIHOP_PER_KIND)
        kind_dev, kind_test = split_kind(chosen, rng)
        dev += kind_dev
        test += kind_test
        pilot += kind_dev[:8]  # 4 kinds x 8 = 32 pilot questions
    for items in by_kind(financebench).values():
        kind_dev, kind_test = split_kind(items, rng)
        dev += kind_dev
        test += kind_test
        pilot += kind_dev[:6]  # 3 kinds x 6 = 18 pilot questions
    for ids in (pilot, dev, test):
        rng.shuffle(ids)  # so the first 5 or 15 you read are a mix, not all one type
    return {"pilot": pilot, "dev": dev, "test": test}


if __name__ == "__main__":
    sets = build_sets(load_multihop()[1], load_financebench_questions())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(sets, indent=1) + "\n", encoding="utf-8")
    print({name: len(ids) for name, ids in sets.items()})
