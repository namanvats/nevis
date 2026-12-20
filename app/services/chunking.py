import re
from dataclasses import dataclass

from app.constants import MIN_CHUNK_FILL_RATIO

# In order of preference: paragraph end, sentence end, any whitespace.
_BOUNDARIES = (re.compile(r"\n\s*\n"), re.compile(r"[.!?]\s+"), re.compile(r"\s+"))
_WHITESPACE = re.compile(r"\s")


@dataclass(frozen=True)
class Chunk:
    """A span of the source text: ``text == source[start:end]``."""

    index: int
    start: int
    end: int
    text: str


def with_title(title: str, chunk: str) -> str:
    """The text a model sees for a chunk: the title says what an anonymous passage belongs to."""
    return f"{title}\n\n{chunk}"


def chunk_text(text: str, *, size: int, overlap: int) -> list[Chunk]:
    """Split text into overlapping chunks of at most ``size`` characters, covering all of it.

    ``overlap`` must be below ``MIN_CHUNK_FILL_RATIO * size`` (enforced by Settings), which
    guarantees that every chunk starts after the previous one.
    """
    chunks: list[Chunk] = []
    position = 0
    while position < len(text):
        window_end = position + size
        is_last = window_end >= len(text)
        cut = len(text) if is_last else _find_cut(text, position, window_end)

        raw = text[position:cut]
        content = raw.strip()
        if content:
            start = position + raw.index(content)
            chunks.append(Chunk(len(chunks), start, start + len(content), content))
        if is_last:
            break
        position = _align_to_word(text, cut - overlap, cut)
    return chunks


def _find_cut(text: str, start: int, end: int) -> int:
    earliest = start + int((end - start) * MIN_CHUNK_FILL_RATIO)
    for boundary in _BOUNDARIES:
        matches = list(boundary.finditer(text, earliest, end))
        if matches:
            return matches[-1].end()
    return end  # one unbroken run of characters


def _align_to_word(text: str, start: int, end: int) -> int:
    """Move the overlap's start past a partial word, if it contains a word break."""
    match = _WHITESPACE.search(text, start, end)
    return match.end() if match else start
