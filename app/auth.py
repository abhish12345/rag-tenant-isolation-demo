from secrets import compare_digest

from fastapi import Header, HTTPException

from app.config import settings


def get_tenant_id(api_key: str) -> str | None:
    if not api_key.isascii():
        return None
    for tenant, key in settings.tenant_api_keys.items():
        if compare_digest(api_key, key):
            return tenant
    return None


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    tenant_id = get_tenant_id(x_api_key or "")
    if tenant_id is None:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return tenant_id
