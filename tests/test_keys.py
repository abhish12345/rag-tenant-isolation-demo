import pytest
from pydantic import ValidationError

from app.auth import get_tenant_id
from app.config import Settings, settings
from tests.conftest import ALPHA_KEY


def test_public_keys_disabled(monkeypatch):
    monkeypatch.setattr(settings, "tenant_api_keys", {})
    assert get_tenant_id(ALPHA_KEY) is None


def test_key_mapping():
    config = Settings(_env_file=None, tenant_api_keys={"tenant_alpha": ALPHA_KEY})
    assert ALPHA_KEY not in repr(config)


@pytest.mark.parametrize("keys", [
    {"alpha": ALPHA_KEY, "beta": ALPHA_KEY},
    {"alpha": "short"},
    {"bad tenant": ALPHA_KEY},
])
def test_invalid_mapping(keys):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, tenant_api_keys=keys)


@pytest.mark.parametrize("existing", [True, False])
def test_init_env(tmp_path, existing, monkeypatch):
    from scripts.init_env import initialize

    monkeypatch.delenv("TENANT_API_KEYS", raising=False)
    path = tmp_path / ".env"
    (tmp_path / ".env.example").write_text("TENANT_API_KEYS={}")
    if existing:
        path.write_text("LOG_LEVEL=DEBUG")
    assert initialize(tmp_path)
    before = path.read_bytes()
    assert not initialize(tmp_path)
    assert before == path.read_bytes()
    if existing:
        assert before.startswith(b"LOG_LEVEL=DEBUG")
    keys = Settings(_env_file=path).tenant_api_keys
    assert set(keys) == {"tenant_alpha", "tenant_beta"}
    assert len(set(keys.values())) == 2
