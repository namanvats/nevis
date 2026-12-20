"""Write the API's OpenAPI document to docs/openapi.json."""

import json
from pathlib import Path

from app.main import create_app

OPENAPI_PATH = Path(__file__).resolve().parent.parent / "docs" / "openapi.json"


def render_openapi() -> str:
    return json.dumps(create_app().openapi(), indent=2) + "\n"


if __name__ == "__main__":
    OPENAPI_PATH.write_text(render_openapi())
