"""Deterministic stand-ins for the model provider. No test reaches the network through them."""

import hashlib
import math
import re
from collections.abc import Sequence

from app.config import Settings

TEST_DIMENSIONS = 512

# The small piece of "semantics" the fake understands: every phrase maps to one shared concept.
SYNONYMS = {
    "address proof": "proofofaddress",
    "utility bill": "proofofaddress",
    "identity document": "proofofidentity",
    "passport": "proofofidentity",
}


def make_settings(**overrides: object) -> Settings:
    values = {
        "database_url": "postgresql+asyncpg://unused",
        "qdrant_url": "http://unused",
        "openrouter_api_key": "test-key",
        "chat_model": "fake-chat",
        "embedding_model": "fake-embedding",
        "embedding_dimensions": TEST_DIMENSIONS,
        "search_min_vector_score": 0.2,
        # Off, so that tests decide when documents are retried.
        "reindex_interval_seconds": 0,
        "tenant_api_keys": {"key-a": "tenant-a", "key-b": "tenant-b"},
    }
    return Settings(_env_file=None, **(values | overrides))


class FakeLLM:
    """Embeds text as a bag of hashed words, after replacing synonyms with their concept."""

    def __init__(self) -> None:
        self.answer = "A short summary."
        self.embed_error: Exception | None = None
        self.complete_error: Exception | None = None
        self.rerank_error: Exception | None = None
        # Phrase -> relevance. A document containing none of them scores 0.
        self.relevance: dict[str, float] = {}
        self.rerank_calls: list[list[str]] = []
        self.embed_calls: list[list[str]] = []
        self.prompts: list[str] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        if self.embed_error:
            raise self.embed_error
        return [self._vector(text) for text in texts]

    async def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.complete_error:
            raise self.complete_error
        return self.answer

    async def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        self.rerank_calls.append(list(documents))
        if self.rerank_error:
            raise self.rerank_error
        return [
            max((score for phrase, score in self.relevance.items() if phrase in text), default=0.0)
            for text in documents
        ]

    async def close(self) -> None:
        pass

    @staticmethod
    def _vector(text: str) -> list[float]:
        text = text.lower()
        for phrase, concept in SYNONYMS.items():
            text = text.replace(phrase, concept)
        vector = [0.0] * TEST_DIMENSIONS
        for word in re.findall(r"\w+", text):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest) % TEST_DIMENSIONS] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
