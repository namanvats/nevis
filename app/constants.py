"""Fixed values that are part of the API contract or of an algorithm's definition.

Anything an operator might tune per environment (limits, thresholds, sizes, models) belongs in
``app/config.py`` instead.
"""

from typing import Final

API_TITLE: Final = "Nevis Wealth Search API"
API_VERSION: Final = "1.0.0"
API_KEY_HEADER: Final = "X-API-Key"

# --- Client ranking -------------------------------------------------------------------------
# An exact match beats a substring match, which beats any typo-tolerant (trigram) match. Trigram
# matches score their own similarity, which is capped just by being <= 1.
EXACT_MATCH_SCORE: Final = 1.0
SUBSTRING_MATCH_SCORE: Final = 0.9

# Names and emails identify a client. A description only mentions things about them, so the same
# quality of match there is weaker evidence.
IDENTITY_FIELD_WEIGHT: Final = 1.0
DESCRIPTION_FIELD_WEIGHT: Final = 0.8

# Response scores are normalised to this range.
MIN_SCORE: Final = 0.0
MAX_SCORE: Final = 1.0

# A minimum vector score that excludes nothing, used when a reranker decides what is relevant.
MIN_COSINE_SIMILARITY: Final = -1.0

# --- Chunking -------------------------------------------------------------------------------
# A chunk is only cut at a paragraph/sentence/word boundary that leaves it at least this full.
# Without it, a heading followed by a blank line would become a tiny, context-free chunk.
MIN_CHUNK_FILL_RATIO: Final = 0.5

# The assignment asks for a short summary; without this, a long report yields dozens of points.
# It is asked of the model, not enforced, so a long report can still get one or two more.
SUMMARY_MAX_KEY_POINTS = 10
