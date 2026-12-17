import re

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RAG Tenant Isolation Demo"
    tenant_api_keys: dict[str, str] = Field(default_factory=dict, repr=False)

    @field_validator("tenant_api_keys")
    @classmethod
    def validate_keys(cls, keys: dict[str, str]) -> dict[str, str]:
        if len(set(keys.values())) != len(keys):
            raise ValueError("Each tenant needs a distinct key")
        for tenant, key in keys.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,54}", tenant):
                raise ValueError("Use a lowercase tenant slug up to 55 characters")
            if len(key) < 32 or not key.isascii() or not key.isprintable() or " " in key:
                raise ValueError("Use at least 32 printable ASCII characters without spaces")
        return keys

    version: str = "1.0.0"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "command-r:35b"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = "./chroma_data"
    chroma_in_memory: bool = False
    max_question_length: int = 1000
    default_top_k: int = 5
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)


settings = Settings()
