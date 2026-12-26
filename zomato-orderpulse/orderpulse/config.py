"""Application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


class Settings(BaseSettings):
    """Runtime configuration read from the environment and ``.env``."""

    model_config = SettingsConfigDict(env_prefix="ORDERPULSE_", env_file=".env", extra="ignore")

    root: Path = ROOT
    llm_provider: Literal["offline", "anthropic", "openai"] = "offline"
    llm_api_key: SecretStr | None = Field(default=None, validation_alias="LLM_API_KEY")
    model_name: str | None = Field(default=None, validation_alias="MODEL_NAME")
    llm_base_url: str | None = Field(default=None, validation_alias="LLM_BASE_URL")
    llm_timeout_s: float = 2.5
    embedder: Literal["minilm", "hashing"] = "minilm"
    api_key: SecretStr | None = None
    rate_limit_per_minute: int = 600
    retrieval_alpha: float = 0.7
    max_agent_steps: int = 6

    @property
    def raw_dir(self) -> Path:
        """Raw input files."""
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        """Generated tables."""
        return self.root / "data" / "processed"

    @property
    def policy_dir(self) -> Path:
        """Policy SOP corpus."""
        return self.root / "data" / "policies"

    @property
    def models_dir(self) -> Path:
        """Model registry root."""
        return self.root / "artifacts" / "models"

    @property
    def index_dir(self) -> Path:
        """Policy index files."""
        return self.root / "artifacts" / "index"

    @property
    def audit_db(self) -> Path:
        """SQLite file holding the credit ledger and audit log."""
        return self.root / "artifacts" / "audit.db"

    @property
    def reports_dir(self) -> Path:
        """Generated reports."""
        return self.root / "reports"

    @property
    def eval_dir(self) -> Path:
        """Labelled evaluation sets."""
        return self.root / "eval_sets"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object."""
    return Settings()
