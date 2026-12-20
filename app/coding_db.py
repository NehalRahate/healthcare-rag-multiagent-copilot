"""SQLite persistence for coding submissions (FastAPI side).

Stdlib ``sqlite3`` only — no extra dependency. The DB path comes from the
``CODING_DB_PATH`` environment variable (default ``data/coding.db``,
gitignored). Only PII-redacted text is ever stored; callers must redact
before calling :func:`insert_submission`.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "coding.db"


def db_path() -> Path:
    return Path(os.getenv("CODING_DB_PATH", str(_DEFAULT)))


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS coding_submissions (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            case_ref TEXT DEFAULT '',
            source_name TEXT DEFAULT '',
            coder_notes TEXT DEFAULT '',
            codes_json TEXT NOT NULL DEFAULT '[]',
            predictions_json TEXT NOT NULL DEFAULT '[]',
            document_excerpt TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'submitted'
        )
        """
    )
    return conn


def insert_submission(*, case_ref: str, source_name: str, coder_notes: str,
                      codes: list[dict], predictions: list[dict],
                      document_excerpt: str) -> dict:
    receipt_id = f"FA-{uuid.uuid4().hex[:10].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO coding_submissions VALUES (?,?,?,?,?,?,?,?,?)",
            (receipt_id, created_at, case_ref, source_name, coder_notes,
             json.dumps(codes), json.dumps(predictions),
             document_excerpt[:2000], "submitted"),
        )
    return {"receipt_id": receipt_id, "created_at": created_at,
            "status": "submitted", "codes_saved": len(codes)}


def list_submissions(limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM coding_submissions ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["codes"] = json.loads(data.pop("codes_json") or "[]")
    data["predictions"] = json.loads(data.pop("predictions_json") or "[]")
    return data


def stats() -> dict:
    submissions = list_submissions(limit=1000)
    codes = [code for sub in submissions for code in sub["codes"]]
    confidences = [c["confidence"] for c in codes
                   if isinstance(c.get("confidence"), (int, float))]
    return {
        "submissions": len(submissions),
        "codes_submitted": len(codes),
        "icd_codes": sum(1 for c in codes if c.get("type") == "ICD-10"),
        "cpt_codes": sum(1 for c in codes if c.get("type") == "CPT"),
        "avg_confidence": (round(sum(confidences) / len(confidences), 3)
                           if confidences else None),
        "last_submission_at": (submissions[0]["created_at"]
                               if submissions else None),
    }
