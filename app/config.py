"""Environment-driven settings. The only place where limits, thresholds and models are defined."""

from functools import lru_cache
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    SecretStr,
    StringConstraints,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.constants import MAX_SCORE, MIN_CHUNK_FILL_RATIO, MIN_SCORE


def _require_secret(value: SecretStr) -> SecretStr:
    if not value.get_secret_value().strip():
        raise ValueError("must not be blank")
    return value


def _blank_as_none(value: object) -> object:
    return None if value == "" else value


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonBlankSecret = Annotated[SecretStr, AfterValidator(_require_secret)]
PositiveInt = Annotated[int, Field(gt=0)]
UnitScore = Annotated[float, Field(ge=MIN_SCORE, le=MAX_SCORE)]


class Settings(BaseSettings):
    """Values without a default must be set in the environment; see ``.env.example``."""

    # hide_input_in_errors keeps a malformed secret out of the startup traceback.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    log_level: NonBlank = "INFO"

    # Storage
    database_url: NonBlankSecret
    qdrant_url: NonBlank
    qdrant_collection: NonBlank = "document_chunks"
    qdrant_timeout_seconds: PositiveInt = 10

    # LLM provider (any OpenAI-compatible endpoint)
    openrouter_api_key: NonBlankSecret
    openrouter_base_url: NonBlank = "https://openrouter.ai/api/v1"
    chat_model: NonBlank
    # Thinking depth for models that reason. Blank sends nothing, for models that do not.
    chat_reasoning_effort: Annotated[NonBlank | None, BeforeValidator(_blank_as_none)] = None
    embedding_model: NonBlank
    embedding_dimensions: PositiveInt
    llm_timeout_seconds: Annotated[float, Field(gt=0)] = 30.0
    llm_max_retries: Annotated[int, Field(ge=0)] = 2

    # Reranking of document results. When off, they are ranked by vector similarity alone.
    reranker_enabled: bool = False
    reranker_model: Annotated[NonBlank | None, BeforeValidator(_blank_as_none)] = None
    reranker_min_score: UnitScore = 0.05

    # Features
    summary_enabled: bool = True
    search_query_expansion: bool = False

    # Search
    search_min_vector_score: UnitScore
    search_min_trigram_score: UnitScore = 0.3
    search_top_k_chunks: PositiveInt = 30
    search_query_max_chars: PositiveInt = 256
    search_default_limit: PositiveInt = 10
    search_max_limit: PositiveInt = 50

    # Documents
    max_document_chars: PositiveInt = 64_000
    chunk_size: PositiveInt = 800
    chunk_overlap: Annotated[int, Field(ge=0)] = 100
    reindex_batch_size: PositiveInt = 100
    # How often the API retries documents that are not indexed. 0 turns this off.
    reindex_interval_seconds: Annotated[int, Field(ge=0)] = 15
    # A document still pending after this long was interrupted. It must be longer than the model
    # calls made while a document is being added, or the same document is processed twice.
    reindex_pending_after_seconds: PositiveInt = 300

    # Tenancy: API key -> tenant id
    tenant_api_keys: Annotated[dict[NonBlankSecret, NonBlank], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_related_values(self) -> Self:
        if self.chunk_overlap >= self.chunk_size * MIN_CHUNK_FILL_RATIO:
            # Otherwise the next chunk could start at or before the current one, forever.
            raise ValueError(
                f"CHUNK_OVERLAP must be below {MIN_CHUNK_FILL_RATIO:.0%} of CHUNK_SIZE"
            )
        if self.reranker_enabled and self.reranker_model is None:
            raise ValueError("RERANKER_MODEL is required when RERANKER_ENABLED is true")
        if self.search_default_limit > self.search_max_limit:
            raise ValueError("SEARCH_DEFAULT_LIMIT must not exceed SEARCH_MAX_LIMIT")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
