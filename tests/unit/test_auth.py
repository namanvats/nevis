import pytest
from pydantic import SecretStr

from app.auth import resolve_tenant

KEYS = {SecretStr("key-a"): "tenant-a", SecretStr("key-b"): "tenant-b"}


@pytest.mark.parametrize(
    ("api_key", "tenant"),
    [
        ("key-a", "tenant-a"),
        ("key-b", "tenant-b"),
        ("", None),
        ("key", None),
        ("KEY-A", None),
        ("key-a ", None),
        ("tenant-a", None),
        ("clé", None),
    ],
)
def test_resolve_tenant(api_key: str, tenant: str | None) -> None:
    assert resolve_tenant(api_key, KEYS) == tenant
