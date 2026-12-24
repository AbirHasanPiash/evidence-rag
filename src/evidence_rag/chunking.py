"""Split text into overlapping chunks that remember exactly where they came from."""

import re
from dataclasses import dataclass

WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    start: int  # character offset of the first word in the source text
    end: int  # offset just past the last word
    text: str


def chunk_words(text: str, size: int, overlap: int = 0) -> list[Chunk]:
    """Chunks of `size` words; each repeats the last `overlap` words of the one before.

    The same rules as week 0's chunk_words, but each chunk now keeps its character offsets,
    so a retrieved chunk can be checked against the exact sentence the answer needs.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")
    words = list(WORD.finditer(text))
    chunks: list[Chunk] = []
    step = size - overlap
    for first in range(0, len(words), step):
        last = min(first + size, len(words)) - 1
        start, end = words[first].start(), words[last].end()
        chunks.append(Chunk(start, end, text[start:end]))
        if first + size >= len(words):
            break
    return chunks
