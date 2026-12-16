import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict

from sqlalchemy import Integer, String, Text, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from .database import Base

GENESIS_HASH = "0" * 64


class RankingAuditLog(Base):
    __tablename__ = "ranking_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp_utc: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_email: Mapped[str] = mapped_column(String(128), nullable=False)
    actor_role: Mapped[str] = mapped_column(String(64), nullable=False)
    scoring_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    top_candidate_id: Mapped[str] = mapped_column(String(64), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    row_hash: Mapped[str] = mapped_column(String(64), nullable=False)


def compute_row_hash(
    prev_hash: str,
    timestamp_utc: str,
    actor_email: str,
    actor_role: str,
    scoring_mode: str,
    top_candidate_id: str,
    details_json: str,
) -> str:
    payload = "|".join(
        [prev_hash, timestamp_utc, actor_email, actor_role, scoring_mode, top_candidate_id, details_json]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def append_audit_entry(
    db: Session,
    actor_email: str,
    actor_role: str,
    scoring_mode: str,
    top_candidate_id: str,
    details: Dict[str, Any],
) -> RankingAuditLog:
    last = db.execute(select(RankingAuditLog).order_by(RankingAuditLog.id.desc()).limit(1)).scalar_one_or_none()
    prev_hash = last.row_hash if last else GENESIS_HASH
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    details_json = json.dumps(details, sort_keys=True)
    row_hash = compute_row_hash(
        prev_hash, timestamp_utc, actor_email, actor_role, scoring_mode, top_candidate_id, details_json
    )
    row = RankingAuditLog(
        timestamp_utc=timestamp_utc,
        actor_email=actor_email,
        actor_role=actor_role,
        scoring_mode=scoring_mode,
        top_candidate_id=top_candidate_id,
        details_json=details_json,
        prev_hash=prev_hash,
        row_hash=row_hash,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def verify_audit_chain(db: Session) -> Dict[str, Any]:
    rows = db.execute(select(RankingAuditLog).order_by(RankingAuditLog.id.asc())).scalars().all()
    expected_prev = GENESIS_HASH
    for row in rows:
        if row.prev_hash != expected_prev:
            return {"valid": False, "checked_rows": len(rows), "broken_at_id": row.id, "reason": "prev_hash_mismatch"}
        recomputed = compute_row_hash(
            row.prev_hash,
            row.timestamp_utc,
            row.actor_email,
            row.actor_role,
            row.scoring_mode,
            row.top_candidate_id,
            row.details_json,
        )
        if row.row_hash != recomputed:
            return {"valid": False, "checked_rows": len(rows), "broken_at_id": row.id, "reason": "row_hash_tampered"}
        expected_prev = row.row_hash
    return {"valid": True, "checked_rows": len(rows), "head_hash": expected_prev}
