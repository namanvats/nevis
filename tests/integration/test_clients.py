import json
from datetime import datetime, timedelta
from uuid import UUID, uuid4

import pytest

from tests.integration.conftest import Stack, add_client

pytestmark = pytest.mark.integration


async def test_create_and_get(stack: Stack) -> None:
    created = await add_client(stack.a, description="VIP", social_links=["https://x.com/jd"])
    UUID(created["id"])
    assert datetime.fromisoformat(created["created_at"]).utcoffset() == timedelta(0)
    assert created["description"] == "VIP"
    assert created["social_links"] == ["https://x.com/jd"]
    assert "tenant_id" not in created
    assert (await stack.a.get(f"/clients/{created['id']}")).json() == created


async def test_optional_fields_have_defaults(stack: Stack) -> None:
    created = await add_client(stack.a)
    assert created["description"] is None
    assert created["social_links"] == []


async def test_duplicate_email_is_a_conflict_ignoring_case(stack: Stack) -> None:
    await add_client(stack.a, email="john.doe@neviswealth.com")
    response = await stack.a.post(
        "/clients",
        json={"first_name": "J", "last_name": "D", "email": "JOHN.DOE@NevisWealth.com"},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


@pytest.mark.parametrize(
    "change",
    [
        {"email": "not-an-email"},
        {"email": None},
        {"first_name": "  "},
        {"last_name": "bad\x00name"},
        {"description": "bad\x00text"},
        {"description": "\ud800"},
        {"social_links": "https://x.com"},
    ],
)
async def test_invalid_input(stack: Stack, change: dict) -> None:
    body = {"first_name": "John", "last_name": "Doe", "email": "john@example.com"} | change
    # Encoded here because httpx cannot send a lone surrogate, while a raw JSON body can.
    response = await stack.a.post("/clients", content=json.dumps(body))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_unknown_client(stack: Stack) -> None:
    response = await stack.a.get(f"/clients/{uuid4()}")
    assert response.status_code == 404
    assert response.json() == {"error": {"code": "not_found", "message": "Client not found"}}
    assert (await stack.a.get("/clients/not-a-uuid")).status_code == 422


async def test_unknown_route_uses_the_same_error_body(stack: Stack) -> None:
    response = await stack.a.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
