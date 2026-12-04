"""audit_log.py - stores every Model 2 estimate so it can be checked later."""
import json
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from estimate_stage import estimate_stage

DB_PATH = "oracare_audit.db"

SCHEMA = """CREATE TABLE IF NOT EXISTS estimates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    age REAL, sex TEXT, site TEXT, tumor_mm REAL,
    stage_estimate TEXT, abstained INTEGER, confidence_score REAL,
    scores_json TEXT, model_version TEXT)"""


def _connect(db_path):
    con = sqlite3.connect(db_path)
    con.execute(SCHEMA)
    return con


def log_estimate(intake, result, db_path=DB_PATH):
    """Save one estimate with its inputs. Returns the new row id."""
    size = intake.get("tumor_mm")
    size = None if size in (None, "") else float(size)
    con = _connect(db_path)
    with con:
        cur = con.execute(
            "INSERT INTO estimates (created_utc, age, sex, site, tumor_mm, stage_estimate,"
            " abstained, confidence_score, scores_json, model_version)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             float(intake["age"]), intake["sex"], intake["site"], size,
             result["stage_estimate"], int(result["abstained"]),
             result["confidence_score"], json.dumps(result["scores"]),
             result["model_version"]))
    row_id = cur.lastrowid
    con.close()
    return row_id


def estimate_and_log(intake, bundle, db_path=DB_PATH):
    """Run the estimate, then log it. Invalid inputs raise before anything is logged."""
    result = estimate_stage(intake, bundle)
    result["log_id"] = log_estimate(intake, result, db_path)
    return result


def recent(n=5, db_path=DB_PATH):
    """Return the latest n logged estimates as a table."""
    con = _connect(db_path)
    df = pd.read_sql_query("SELECT * FROM estimates ORDER BY id DESC LIMIT ?", con, params=(n,))
    con.close()
    return df