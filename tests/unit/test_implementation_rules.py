"""Enforces the code rules that ruff cannot. Magic numbers are covered by PLR2004."""

import ast
import json
from pathlib import Path

import pytest

from scripts.export_openapi import OPENAPI_PATH, render_openapi

ROOT = Path(__file__).parents[2]
SOURCES = [path for folder in ("app", "scripts") for path in (ROOT / folder).rglob("*.py")]


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: str(path.relative_to(ROOT)))
def test_no_hard_coded_slices(path: Path) -> None:
    """``content[:500]`` silently drops data. Validate and reject instead."""
    offenders = [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Slice)
        and any(isinstance(bound, ast.Constant) for bound in (node.lower, node.upper))
    ]
    assert not offenders, f"{path}: hard-coded slice on lines {offenders}"


def test_exported_openapi_is_current() -> None:
    """If this fails, run: uv run python -m scripts.export_openapi"""
    assert json.loads(OPENAPI_PATH.read_text()) == json.loads(render_openapi())
