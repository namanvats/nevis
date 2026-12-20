from uuid import uuid4

import pytest

from app.repositories.clients import escape_like
from app.services.search_service import best_hit_per_document, normalise_score
from app.vectorstore.base import ChunkHit


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [("plain", "plain"), ("100%", r"100\%"), ("a_b", r"a\_b"), ("a\\b", r"a\\b"), (r"\%", r"\\\%")],
)
def test_escape_like(raw: str, escaped: str) -> None:
    assert escape_like(raw) == escaped


@pytest.mark.parametrize(("raw", "expected"), [(-0.2, 0.0), (0.4, 0.4), (1.0000001, 1.0)])
def test_normalise_score(raw: float, expected: float) -> None:
    assert normalise_score(raw) == expected


def test_best_hit_per_document_keeps_the_highest_chunk() -> None:
    first, second = uuid4(), uuid4()
    hits = [
        ChunkHit("t", first, 0, 10, 0.5),
        ChunkHit("t", first, 10, 20, 0.9),
        ChunkHit("t", second, 0, 10, 0.7),
        ChunkHit("t", first, 20, 30, 0.6),
    ]
    best = best_hit_per_document(hits)
    assert {document: hit.score for document, hit in best.items()} == {first: 0.9, second: 0.7}
