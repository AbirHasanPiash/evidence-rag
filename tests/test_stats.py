import numpy as np

from evidence_rag.stats import bootstrap_interval


def test_more_questions_give_a_narrower_interval() -> None:
    low, high = bootstrap_interval(np.tile([0.0, 1.0], 10))
    low_many, high_many = bootstrap_interval(np.tile([0.0, 1.0], 200))
    assert low < low_many < 0.5 < high_many < high


def test_the_order_of_the_questions_does_not_matter() -> None:
    values = np.array([0.0, 1.0, 0.5, 0.0, 1.0, 0.0])
    assert bootstrap_interval(values) == bootstrap_interval(values[::-1])


def test_overlapping_intervals_can_hide_a_real_difference() -> None:
    old = np.tile([0.0, 0.5, 1.0], 12)  # 36 questions
    new = old.copy()
    new[[0, 3, 6, 9, 12]] = 0.6  # better on 5 questions, worse on none
    assert bootstrap_interval(new)[0] < bootstrap_interval(old)[1]  # the two intervals overlap
    assert bootstrap_interval(new - old)[0] > 0  # the difference per question is still clear
