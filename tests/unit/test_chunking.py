from itertools import pairwise

import pytest

from app.services.chunking import Chunk, chunk_text


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("Utility bill.", size=100, overlap=10) == [Chunk(0, 0, 13, "Utility bill.")]


def test_blank_text_has_no_chunks() -> None:
    assert chunk_text("  \n\n ", size=100, overlap=10) == []


def test_prefers_paragraph_over_sentence_over_word() -> None:
    paragraph = "One two. Three four.\n\nFive six. Seven eight nine ten"
    assert chunk_text(paragraph, size=35, overlap=0)[0].text == "One two. Three four."
    sentence = "One two three four five. Six seven eight nine ten"
    assert chunk_text(sentence, size=35, overlap=0)[0].text == "One two three four five."
    words = "one two three four five six seven eight nine"
    assert chunk_text(words, size=22, overlap=0)[0].text == "one two three four"


def test_early_boundary_does_not_create_a_tiny_chunk() -> None:
    text = "Title\n\n" + "word " * 50
    assert len(chunk_text(text, size=100, overlap=10)[0].text) >= 50


def test_consecutive_chunks_overlap_at_a_word_start() -> None:
    text = " ".join(f"word{number}" for number in range(100))
    chunks = chunk_text(text, size=100, overlap=20)
    for previous, current in pairwise(chunks):
        assert previous.start < current.start < previous.end
        assert current.text.startswith("word")


@pytest.mark.parametrize(
    "text",
    [
        "x" * 100_000,
        "Sentence one. Sentence two!\n\nNew paragraph? " * 2_000,
        "\n\n  a  \n\n" * 5_000,
        "日本語の文章です。" * 3_000,
    ],
    ids=["unbroken", "prose", "mostly-whitespace", "no-spaces"],
)
def test_huge_input_is_fully_covered(text: str) -> None:
    chunks = chunk_text(text, size=800, overlap=100)
    covered = 0
    for number, chunk in enumerate(chunks):
        assert chunk.index == number
        assert chunk.text == text[chunk.start : chunk.end]
        assert len(chunk.text) <= 800
        # Nothing but whitespace may fall between chunks.
        assert not text[covered : chunk.start].strip()
        covered = chunk.end
    assert not text[covered:].strip()
