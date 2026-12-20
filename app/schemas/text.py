"""Reusable text field types."""

from typing import Annotated

from pydantic import AfterValidator, StringConstraints


def _reject_nul(value: str) -> str:
    # PostgreSQL text cannot store NUL; without this check it would surface as a 500.
    if "\x00" in value:
        raise ValueError("must not contain NUL characters")
    return value


def _reject_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


Text = Annotated[str, AfterValidator(_reject_nul)]
# The constraints come first: placed after a validator, pydantic checks the length unstripped.
NonBlankText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1), AfterValidator(_reject_nul)
]
# Validated like NonBlankText but stored exactly as submitted.
VerbatimText = Annotated[Text, AfterValidator(_reject_blank)]
