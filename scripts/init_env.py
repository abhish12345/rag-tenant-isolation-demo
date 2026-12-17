"""Create local demo keys without printing secrets or replacing existing values."""
import json
from pathlib import Path
import secrets

from dotenv import dotenv_values


def initialize(root: Path) -> bool:
    path = root / ".env"
    if path.exists() and "TENANT_API_KEYS" in dotenv_values(path, encoding="utf-8-sig"):
        return False
    keys = {f"tenant_{name}": secrets.token_hex(32) for name in ("alpha", "beta")}
    entry = "TENANT_API_KEYS='" + json.dumps(keys) + "'"
    if path.exists():
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n" + entry + "\n")
    else:
        template = (root / ".env.example").read_text(encoding="utf-8")
        path.touch(mode=0o600, exist_ok=False)
        path.write_text(template.replace("TENANT_API_KEYS={}", entry), encoding="utf-8")
    return True


if __name__ == "__main__":
    if initialize(Path(__file__).resolve().parents[1]):
        print("Created local tenant keys in .env. Keep this file private.")
    else:
        print("TENANT_API_KEYS already exists. Left .env unchanged.")
