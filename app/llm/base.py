from collections.abc import Sequence
from typing import Protocol


class LLMError(Exception):
    """The provider answered, but not with something usable."""


class LLMClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        ...

    async def complete(self, prompt: str) -> str:
        """Return the model's full, non-empty answer."""
        ...

    async def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document, in the same order."""
        ...

    async def close(self) -> None: ...
