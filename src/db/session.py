"""Database engine, session factory, and inspection repository helpers."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from src.db.models import Base, InspectionRecord


class DatabaseManager:
    """Manages SQLAlchemy engine/sessions for PostgreSQL or local SQLite."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or os.getenv("DATABASE_URL", "sqlite:///./artifacts/visionguard.db")
        if url.startswith("sqlite:///"):
            db_path = Path(url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)
            connect_args = {"check_same_thread": False}
        else:
            connect_args = {}

        self.database_url = url
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)

    def init_db(self) -> None:
        """Create tables if they do not exist."""
        Base.metadata.create_all(bind=self.engine)

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def save_inspection(self, record: InspectionRecord) -> InspectionRecord:
        with self.session() as db:
            db.add(record)
            db.flush()
            db.refresh(record)
            db.expunge(record)
            return record

    def get_inspection(self, inspection_id: str) -> InspectionRecord | None:
        with self.session() as db:
            stmt = select(InspectionRecord).where(
                InspectionRecord.inspection_id == inspection_id
            )
            rec = db.execute(stmt).scalar_one_or_none()
            if rec is not None:
                db.expunge(rec)
            return rec

    def list_inspections(self, limit: int = 100) -> list[InspectionRecord]:
        with self.session() as db:
            stmt = (
                select(InspectionRecord)
                .order_by(InspectionRecord.created_at.desc(), InspectionRecord.id.desc())
                .limit(limit)
            )
            rows = list(db.execute(stmt).scalars().all())
            for r in rows:
                db.expunge(r)
            return rows

    def get_metrics_summary(self) -> dict[str, object]:
        with self.session() as db:
            total = int(db.execute(select(func.count(InspectionRecord.id))).scalar() or 0)
            anomalies = int(
                db.execute(
                    select(func.count(InspectionRecord.id)).where(
                        InspectionRecord.prediction == "anomaly"
                    )
                ).scalar()
                or 0
            )
            normal = total - anomalies
            avg_ms = float(
                db.execute(select(func.avg(InspectionRecord.processing_time_ms))).scalar() or 0.0
            )

            per_model_rows = db.execute(
                select(
                    InspectionRecord.model,
                    func.count(InspectionRecord.id),
                    func.avg(InspectionRecord.processing_time_ms),
                    func.avg(InspectionRecord.anomaly_score),
                ).group_by(InspectionRecord.model)
            ).all()

            by_model = {
                str(model): {
                    "count": int(cnt),
                    "avg_processing_time_ms": round(float(m_avg or 0.0), 2),
                    "avg_anomaly_score": round(float(s_avg or 0.0), 4),
                }
                for model, cnt, m_avg, s_avg in per_model_rows
            }

        return {
            "total_inspections": total,
            "anomalies_detected": anomalies,
            "normal_products": normal,
            "avg_processing_time_ms": round(avg_ms, 2),
            "by_model": by_model,
        }
