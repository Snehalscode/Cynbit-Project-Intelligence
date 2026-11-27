"""SQLite persistence for analysed inquiries (powers the Overview tab)."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]


def default_db_path() -> Path:
    return Path(os.getenv("CYNBIT_DB_PATH", ROOT / "data" / "processed" / "analysis_history.db"))


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        inquiry TEXT NOT NULL,
        category TEXT NOT NULL,
        confidence REAL NOT NULL,
        complexity TEXT NOT NULL,
        score INTEGER NOT NULL,
        llm_mode TEXT NOT NULL,
        result_json TEXT NOT NULL)""")
    return conn


def save_analysis(result: dict, db_path: Optional[Path] = None) -> int:
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO analyses (created_at, inquiry, category, confidence, complexity, score, llm_mode, result_json)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (result["created_at"], result["inquiry"], result["classification"]["display_label"],
             float(result["classification"]["confidence"]), result["complexity"]["level"],
             int(result["complexity"]["score"]), result["llm_mode"], json.dumps(result)))
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def list_analyses(limit: int = 200, db_path: Optional[Path] = None) -> List[dict]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, created_at, inquiry, category, confidence, complexity, score, llm_mode "
            "FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_analysis(analysis_id: int, db_path: Optional[Path] = None) -> Optional[dict]:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT result_json FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        return json.loads(row["result_json"]) if row else None
    finally:
        conn.close()


def summary_stats(db_path: Optional[Path] = None) -> dict:
    rows = list_analyses(limit=100000, db_path=db_path)
    by_cat: dict = {}
    by_cx: dict = {}
    for r in rows:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        by_cx[r["complexity"]] = by_cx.get(r["complexity"], 0) + 1
    return {
        "total": len(rows),
        "by_category": by_cat,
        "by_complexity": by_cx,
        "avg_confidence": (sum(r["confidence"] for r in rows) / len(rows)) if rows else 0.0,
    }
