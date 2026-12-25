import numpy as np
import pytest

from evidence_rag.compare import recall, report


def test_recall_is_the_share_found_in_the_top_k() -> None:
    row = {"ranks": {"a": 2, "b": 7, "c": None}}
    assert recall(row, 5) == pytest.approx(1 / 3)
    assert recall(row, 10) == pytest.approx(2 / 3)


def test_it_subtracts_question_by_question() -> None:
    text = report("old", np.array([0.0, 0.5, 1.0, 1.0]), "new", np.array([1.0, 0.5, 1.0, 0.5]))
    assert "difference      +0.125" in text
    assert text.endswith("better on 1, worse on 1, the same on 2")
