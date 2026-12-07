"""Centralized settings and artifact path management for MedIntel."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="MEDINTEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    log_level: str = "INFO"

    # Database configuration (PostgreSQL primary; optional SQLite fallback for local/CI runs)
    database_url: str = "postgresql+psycopg://medintel:medintel@localhost:5432/medintel"
    allow_sqlite_fallback: bool = True
    sqlite_path: str = "medintel_local.db"

    # Pipeline scale & reproducibility
    n_patients: int = Field(default=12500, ge=10000)
    n_abstracts: int = Field(default=25500, ge=25000)
    random_seed: int = 42

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Directory paths
    project_root: Path = Field(default_factory=_default_project_root)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def retrieval_dir(self) -> Path:
        return self.artifacts_dir / "retrieval"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def sqlite_url(self) -> str:
        path = Path(self.sqlite_path)
        if not path.is_absolute():
            path = self.project_root / path
        return f"sqlite:///{path.as_posix()}"

    def ensure_directories(self) -> None:
        for path in (
            self.processed_data_dir,
            self.models_dir,
            self.retrieval_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
