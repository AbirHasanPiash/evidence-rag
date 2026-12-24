from collections import Counter

from evidence_rag.corpora import Question
from evidence_rag.eval_sets import build_sets

KINDS = ("comparison_query", "inference_query", "null_query", "temporal_query")


def fake_questions() -> tuple[list[Question], list[Question]]:
    multihop = [
        Question(f"mh-q{i:04d}", "multihop", KINDS[i % 4], "q", "a", ()) for i in range(800)
    ]
    finance_kinds = ("domain-relevant", "metrics-generated", "novel-generated")
    finance = [
        Question(f"fb-{i}", "financebench", finance_kinds[i % 3], "q", "a", ()) for i in range(150)
    ]
    return multihop, finance


def test_sizes_and_stratification() -> None:
    sets = build_sets(*fake_questions())
    assert len(sets["pilot"]) == 50
    assert len(sets["dev"]) == 136
    assert len(sets["test"]) == 414
    kinds = Counter(int(q[-4:]) % 4 for q in sets["dev"] if q.startswith("mh-q"))
    assert set(kinds.values()) == {25}


def test_pilot_is_inside_dev_and_test_is_separate() -> None:
    sets = build_sets(*fake_questions())
    assert set(sets["pilot"]) <= set(sets["dev"])
    assert not set(sets["dev"]) & set(sets["test"])


def test_the_same_seed_gives_the_same_sets() -> None:
    assert build_sets(*fake_questions()) == build_sets(*fake_questions())


def test_the_first_questions_are_a_mix_of_types() -> None:
    pilot = build_sets(*fake_questions())["pilot"]
    assert len({int(q[-4:]) % 4 if q.startswith("mh-q") else "filing" for q in pilot[:15]}) > 2
