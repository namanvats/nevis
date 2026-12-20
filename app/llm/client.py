"""The only module that talks to a model provider.

It uses the OpenAI SDK against a configurable base URL, so moving between OpenRouter, OpenAI,
Azure, vLLM or Ollama is an environment change rather than a code change.
"""

from collections.abc import Sequence

from openai import AsyncOpenAI, BaseModel, omit

from app.config import Settings
from app.llm.base import LLMError


class _RerankItem(BaseModel):
    index: int
    relevance_score: float


class _RerankResponse(BaseModel):
    results: list[_RerankItem] | None = None


class OpenAICompatibleClient:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncOpenAI(
            api_key=settings.openrouter_api_key.get_secret_value(),
            base_url=settings.openrouter_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        self._chat_model = settings.chat_model
        self._reasoning_effort = settings.chat_reasoning_effort
        self._embedding_model = settings.embedding_model
        self._dimensions = settings.embedding_dimensions
        self._reranker_model = settings.reranker_model

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # "float" is set explicitly because the SDK otherwise asks for base64, which not every
        # OpenAI-compatible provider supports.
        response = await self._client.embeddings.create(
            model=self._embedding_model, input=list(texts), encoding_format="float"
        )
        # Some providers report errors in a 200 response that has no data.
        items = sorted(response.data or [], key=lambda item: item.index)
        if len(items) != len(texts):
            raise LLMError(f"Expected {len(texts)} embeddings, received {len(items)}")
        vectors = [item.embedding for item in items]
        for vector in vectors:
            if len(vector) != self._dimensions:
                raise LLMError(
                    f"{self._embedding_model} returned {len(vector)} dimensions, but "
                    f"EMBEDDING_DIMENSIONS is {self._dimensions}"
                )
        return vectors

    async def complete(self, prompt: str) -> str:
        response = await self._client.chat.completions.create(
            model=self._chat_model,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort=self._reasoning_effort or omit,
        )
        if not response.choices:
            raise LLMError("The chat model returned no choices")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("The chat model's answer was cut off")
        answer = (choice.message.content or "").strip()
        if not answer:
            raise LLMError("The chat model returned an empty answer")
        return answer

    async def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        # The SDK has no rerank method. Its generic post keeps the same key, timeout and retries.
        response = await self._client.post(
            "/rerank",
            cast_to=_RerankResponse,
            body={"model": self._reranker_model, "query": query, "documents": list(documents)},
        )
        scores = {item.index: item.relevance_score for item in response.results or []}
        if scores.keys() != set(range(len(documents))):
            raise LLMError(f"Expected {len(documents)} rerank scores, received {len(scores)}")
        return [scores[index] for index in range(len(documents))]

    async def close(self) -> None:
        await self._client.close()
