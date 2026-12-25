import pytest

from evidence_rag.chunking import chunk_words


def texts(text: str, size: int, overlap: int = 0) -> list[str]:
    return [chunk.text for chunk in chunk_words(text, size, overlap)]


@pytest.mark.parametrize(
    ("text", "size", "overlap", "expected"),
    [
        ("a b c d e", 2, 0, ["a b", "c d", "e"]),
        ("a b c d e", 3, 1, ["a b c", "c d e"]),
        ("one", 5, 0, ["one"]),
        ("", 3, 0, []),
        ("  spaced   out\ttext\n", 2, 0, ["spaced   out", "text"]),
    ],
)
def test_chunk_words(text: str, size: int, overlap: int, expected: list[str]) -> None:
    assert texts(text, size, overlap) == expected


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (3, 3), (3, -1)])
def test_rejects_bad_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="must be"):
        chunk_words("a b c", size, overlap)


def test_offsets_point_back_into_the_source() -> None:
    text = "The  quick brown\nfox jumps over the lazy dog"
    for chunk in chunk_words(text, 3, 1):
        assert text[chunk.start : chunk.end] == chunk.text


def test_every_word_survives() -> None:
    text = " ".join(f"w{i}" for i in range(23))
    seen = {word for chunk in texts(text, 5, 2) for word in chunk.split()}
    assert seen == set(text.split())


def test_word_order_is_preserved() -> None:
    text = " ".join(f"w{i}" for i in range(23))
    chunks = texts(text, 5, 2)

    seen = []
    for chunk in chunks:
        seen.extend(chunk.split())

    assert list(dict.fromkeys(seen)) == text.split()
