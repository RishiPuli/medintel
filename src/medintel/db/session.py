"""Database engine creation, session dependency, and bulk seeding utilities."""

from __future__ import annotations

import json
import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from medintel.config import Settings, get_settings
from medintel.db.models import (
    Base,
    MedicalAbstract,
    ModelEvaluation,
    PatientEncounter,
    RiskFactorStatistic,
)

logger = logging.getLogger(__name__)


def _normalize_database_url(url: str) -> str:
    """Normalize PaaS Postgres URLs (postgres:// or postgresql://) for SQLAlchemy + psycopg3."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def build_engine(settings: Settings | None = None) -> tuple[Engine, str]:
    """Create SQLAlchemy Engine targeting PostgreSQL with optional SQLite fallback."""
    cfg = settings or get_settings()
    primary_url = _normalize_database_url(cfg.database_url)

    if primary_url.startswith("sqlite"):
        engine = create_engine(
            primary_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
        return engine, "sqlite"

    engine = create_engine(primary_url, pool_pre_ping=True, future=True)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine, "postgresql"
    except Exception as exc:
        if not cfg.allow_sqlite_fallback:
            raise
        logger.warning(
            "PostgreSQL unavailable (%s); falling back to local SQLite at %s",
            exc,
            cfg.sqlite_url,
        )
        sqlite_engine = create_engine(
            cfg.sqlite_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
        return sqlite_engine, "sqlite-fallback"


class DatabaseManager:
    """Manages SQLAlchemy engine, sessionmaker, and lifecycle."""

    def __init__(self, engine: Engine, backend_name: str) -> None:
        self.engine = engine
        self.backend_name = backend_name
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

    def create_tables(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def get_session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()


_DB_MANAGER: DatabaseManager | None = None


def get_db_manager(settings: Settings | None = None) -> DatabaseManager:
    global _DB_MANAGER
    if _DB_MANAGER is None:
        engine, backend = build_engine(settings)
        mgr = DatabaseManager(engine=engine, backend_name=backend)
        mgr.create_tables()
        _DB_MANAGER = mgr
    return _DB_MANAGER


def reset_db_manager(engine: Engine | None = None, backend_name: str = "custom") -> DatabaseManager:
    """Reset global DB manager (useful for tests)."""
    global _DB_MANAGER
    if engine is not None:
        mgr = DatabaseManager(engine=engine, backend_name=backend_name)
        mgr.create_tables()
        _DB_MANAGER = mgr
        return mgr
    _DB_MANAGER = None
    return get_db_manager()


def get_db() -> Generator[Session, None, None]:
    yield from get_db_manager().get_session()


def _chunked_insert(session: Session, model_cls: type[Base], records: list[dict[str, Any]], chunk_size: int = 2000) -> None:
    for start in range(0, len(records), chunk_size):
        session.bulk_insert_mappings(model_cls, records[start : start + chunk_size])
    session.commit()


def seed_database_from_artifacts(
    db: Session,
    patients_csv: Path,
    abstracts_csv: Path,
    hypothesis_json: Path,
    ml_report_json: Path,
    retrieval_report_json: Path,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Seed PostgreSQL/SQLite tables from generated datasets and evaluation reports."""
    counts: dict[str, Any] = {}

    existing_patients = db.scalar(select(func.count(PatientEncounter.id))) or 0
    if (existing_patients == 0 or force_refresh) and patients_csv.exists():
        if force_refresh and existing_patients > 0:
            db.query(PatientEncounter).delete()
            db.commit()
        p_df = pd.read_csv(patients_csv)
        p_df["zip3"] = p_df["zip3"].astype(str).str.zfill(3)
        p_df["age_capped_90plus"] = p_df["age_capped_90plus"].astype(bool)
        records = p_df.to_dict(orient="records")
        _chunked_insert(db, PatientEncounter, records, chunk_size=2500)
        counts["patient_encounters_inserted"] = len(records)
    else:
        counts["patient_encounters_existing"] = int(existing_patients)

    existing_abstracts = db.scalar(select(func.count(MedicalAbstract.id))) or 0
    if (existing_abstracts == 0 or force_refresh) and abstracts_csv.exists():
        if force_refresh and existing_abstracts > 0:
            db.query(MedicalAbstract).delete()
            db.commit()
        a_df = pd.read_csv(abstracts_csv)
        records = a_df.to_dict(orient="records")
        _chunked_insert(db, MedicalAbstract, records, chunk_size=2500)
        counts["medical_abstracts_inserted"] = len(records)
    else:
        counts["medical_abstracts_existing"] = int(existing_abstracts)

    if hypothesis_json.exists():
        payload = json.loads(hypothesis_json.read_text(encoding="utf-8"))
        db.query(RiskFactorStatistic).delete()
        db.commit()
        _chunked_insert(db, RiskFactorStatistic, payload.get("results", []), chunk_size=200)
        counts["risk_factor_statistics_upserted"] = len(payload.get("results", []))

    for comp_name, path in (
        ("readmission_xgboost", ml_report_json),
        ("evidence_retrieval", retrieval_report_json),
    ):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            row = db.scalar(select(ModelEvaluation).where(ModelEvaluation.component == comp_name))
            if row is None:
                db.add(ModelEvaluation(component=comp_name, metrics_json=data))
            else:
                row.metrics_json = data
            db.commit()
            counts[f"evaluation_{comp_name}"] = "saved"

    return counts
