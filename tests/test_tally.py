import pytest

from evidence_rag.tally import cross_table, read_column, share_table


def test_spelling_differences_from_a_spreadsheet_are_merged() -> None:
    rows = [{"pass_fail": "Pass"}, {"pass_fail": "pass "}, {"pass_fail": "FAIL"}]
    assert read_column(rows, "pass_fail") == ["pass", "pass", "fail"]


def test_a_missing_column_is_explained() -> None:
    with pytest.raises(SystemExit, match="This sheet has: qid"):
        read_column([{"qid": "1"}], "pass_fail")


def test_the_tables_count_and_split() -> None:
    values = ["fail", "fail", "fail", "pass"]
    assert share_table(values)[2].startswith("| fail | 3 | 75% (")
    groups = ["none", "none", "all", "all"]
    assert cross_table(values, groups)[2:] == ["| all | 1 | 1 |", "| none | 2 | 0 |"]
