from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai import omit

from app.llm.base import LLMError
from app.llm.client import OpenAICompatibleClient
from app.llm.query_expansion import expand_query
from app.llm.summarizer import summarize
from tests.fakes import FakeLLM, make_settings


async def test_summary_prompt_contains_the_complete_document() -> None:
    llm = FakeLLM()
    content = "start " + "x" * 99_000 + " end"
    assert await summarize(llm, "My title", content) == llm.answer
    assert content in llm.prompts[0]
    assert "My title" in llm.prompts[0]


async def test_summary_accepts_braces_in_content() -> None:
    llm = FakeLLM()
    await summarize(llm, "{title}", "{content} {0}")
    assert "{content} {0}" in llm.prompts[0]


async def test_expansion_cleans_and_deduplicates_terms() -> None:
    llm = FakeLLM()
    llm.answer = "utility bill\n\n  bank statement \nutility bill\nAddress Proof\n"
    assert await expand_query(llm, "address proof") == ["utility bill", "bank statement"]


def _client(
    *,
    embeddings: object = None,
    completion: object = None,
    reranking: object = None,
    **overrides: object,
) -> OpenAICompatibleClient:
    client = OpenAICompatibleClient(make_settings(embedding_dimensions=2, **overrides))
    client._client = SimpleNamespace(
        embeddings=SimpleNamespace(create=AsyncMock(return_value=embeddings)),
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=completion))
        ),
        post=AsyncMock(return_value=reranking),
    )
    return client


def _embeddings(*items: tuple[int, list[float]]) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=v) for i, v in items])


def _completion(content: str | None, finish_reason: str = "stop") -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


async def test_embeddings_are_one_request_in_input_order() -> None:
    client = _client(embeddings=_embeddings((1, [0.0, 1.0]), (0, [1.0, 0.0])))
    assert await client.embed(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]
    client._client.embeddings.create.assert_awaited_once()


@pytest.mark.parametrize(
    "response",
    [SimpleNamespace(data=None), _embeddings((0, [1.0, 0.0])), _embeddings((0, [1.0]), (1, [1.0]))],
    ids=["no-data", "too-few", "wrong-dimensions"],
)
async def test_unusable_embeddings_raise(response: SimpleNamespace) -> None:
    with pytest.raises(LLMError):
        await _client(embeddings=response).embed(["first", "second"])


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(choices=None),
        _completion(None),
        _completion("  "),
        _completion("This sentence is cut", finish_reason="length"),
    ],
    ids=["no-choices", "no-content", "blank", "cut-off"],
)
async def test_unusable_completions_raise(response: SimpleNamespace) -> None:
    with pytest.raises(LLMError):
        await _client(completion=response).complete("prompt")


async def test_completion_is_stripped() -> None:
    assert await _client(completion=_completion(" Done. \n")).complete("prompt") == "Done."


@pytest.mark.parametrize(("configured", "sent"), [("medium", "medium"), ("", omit), (None, omit)])
async def test_reasoning_effort_is_sent_only_when_configured(
    configured: str | None, sent: object
) -> None:
    client = _client(completion=_completion("Done."), chat_reasoning_effort=configured)
    await client.complete("prompt")
    request = client._client.chat.completions.create.await_args.kwargs
    assert request["reasoning_effort"] is sent or request["reasoning_effort"] == sent


def _reranking(*items: tuple[int, float]) -> SimpleNamespace:
    return SimpleNamespace(results=[SimpleNamespace(index=i, relevance_score=s) for i, s in items])


async def test_rerank_scores_follow_the_input_order() -> None:
    client = _client(reranking=_reranking((1, 0.9), (0, 0.1)), reranker_model="ranker")
    assert await client.rerank("q", ["first", "second"]) == [0.1, 0.9]
    request = client._client.post.await_args
    assert request.args == ("/rerank",)
    assert request.kwargs["body"] == {
        "model": "ranker",
        "query": "q",
        "documents": ["first", "second"],
    }


@pytest.mark.parametrize(
    "response",
    [SimpleNamespace(results=None), _reranking((0, 0.5)), _reranking((0, 0.5), (5, 0.5))],
    ids=["no-results", "too-few", "wrong-index"],
)
async def test_unusable_reranking_raises(response: SimpleNamespace) -> None:
    with pytest.raises(LLMError):
        await _client(reranking=response).rerank("q", ["first", "second"])
