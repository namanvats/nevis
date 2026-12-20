import hmac
from collections.abc import Mapping

from pydantic import SecretStr


def resolve_tenant(api_key: str, tenant_api_keys: Mapping[SecretStr, str]) -> str | None:
    """Return the tenant that owns the key, if any.

    Always compares against every configured key, in constant time, so that response times do not
    reveal how close a guess was.
    """
    tenant_id: str | None = None
    for known_key, owner in tenant_api_keys.items():
        if hmac.compare_digest(api_key.encode(), known_key.get_secret_value().encode()):
            tenant_id = owner
    return tenant_id
