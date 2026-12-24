"""PostgreSQL storage and row-by-row validation for export history."""

import csv
import io
import json
import os
import re
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb


FIELDS = {
    "runs": (
        "run_id",
        "flow_id",
        "scheduled_start_at",
        "prediction_at",
        "sla_deadline_at",
    ),
    "events": (
        "event_id",
        "run_id",
        "flow_id",
        "event_ts",
        "observed_at",
        "event_type",
        "payload",
    ),
    "outcomes": ("run_id", "final_status", "finished_at", "y_error", "y_sla_breach"),
}
TIME_FIELDS = {
    "runs": ("scheduled_start_at", "prediction_at", "sla_deadline_at"),
    "events": ("event_ts", "observed_at"),
    "outcomes": ("finished_at",),
}
EVENT_TYPES = {
    "run_started",
    "extract_finished",
    "load_finished",
    "warning",
    "error",
    "retry_started",
    "run_finished",
}
TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


class FileError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5)


def initialize():
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS export_records (
                dataset TEXT NOT NULL, record_key TEXT NOT NULL, value JSONB NOT NULL,
                PRIMARY KEY (dataset, record_key)
            )
        """)


def valid_time(value):
    if not TIMESTAMP.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def parse(dataset, payload):
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    except UnicodeDecodeError as error:
        raise FileError("INVALID_ENCODING") from error
    if not reader.fieldnames:
        raise FileError("EMPTY_FILE")
    if any(field not in reader.fieldnames for field in FIELDS[dataset]):
        raise FileError("MISSING_COLUMNS")
    return reader


def validate(dataset, row, known_runs):
    if not all(row.values()):
        return "MISSING_FIELD"
    if not all(valid_time(row[field]) for field in TIME_FIELDS[dataset]):
        return "INVALID_TIMESTAMP"
    if dataset == "runs":
        if row["sla_deadline_at"] <= row["scheduled_start_at"]:
            return "INVALID_DEADLINE"
        if row["prediction_at"] > row["scheduled_start_at"]:
            return "PREDICTION_AFTER_START"
    if dataset == "events":
        if row["event_type"] not in EVENT_TYPES:
            return "UNKNOWN_EVENT_TYPE"
        try:
            value = json.loads(row["payload"])
        except ValueError:
            return "INVALID_PAYLOAD"
        if not isinstance(value, dict):
            return "INVALID_PAYLOAD"
        if row["observed_at"] < row["event_ts"]:
            return "OBSERVED_BEFORE_EVENT"
        row["payload"] = value
    if dataset == "outcomes":
        if row["final_status"] not in {"success", "failed"} or any(
            row[key] not in {"0", "1"} for key in ("y_error", "y_sla_breach")
        ):
            return "INVALID_LABEL"
        row["y_error"] = int(row["y_error"])
        row["y_sla_breach"] = int(row["y_sla_breach"])
    if dataset != "runs" and row["run_id"] not in known_runs:
        return "UNKNOWN_RUN"
    return None


def checked_rows(dataset, payload, known_runs, existing=None):
    return validate_rows(dataset, parse(dataset, payload), known_runs, existing)


def validate_rows(dataset, entries, known_runs, existing=None):
    keys = set(existing or ())
    records, errors = [], []
    skipped = 0
    for pos, entry in enumerate(entries, 1):
        row = {field: (entry.get(field) or "").strip() for field in FIELDS[dataset]}
        error = validate(dataset, row, known_runs)
        if error:
            errors.append({"row": pos, "code": error})
            continue
        key = row[FIELDS[dataset][0]]
        if key in keys:
            skipped += 1
            continue
        keys.add(key)
        records.append(row)
    counts = dict(
        dataset=dataset,
        total=len(records) + len(errors) + skipped,
        accepted=len(records),
        rejected=len(errors),
        skipped=skipped,
        errors=errors,
    )
    return records, counts


def import_file(dataset, payload):
    incoming = list(parse(dataset, payload))
    primary = FIELDS[dataset][0]
    requested_keys = list({(entry.get(primary) or "").strip() for entry in incoming})
    referenced_runs = (
        list({(entry.get("run_id") or "").strip() for entry in incoming})
        if dataset != "runs"
        else []
    )
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(8850356)")
        current = db.execute(
            """SELECT dataset, record_key FROM export_records
               WHERE (dataset = %s AND record_key = ANY(%s))
                  OR (dataset = 'runs' AND record_key = ANY(%s))""",
            (dataset, requested_keys, referenced_runs),
        ).fetchall()
        known = {key for name, key in current if name == "runs"}
        existing = {key for name, key in current if name == dataset}
        rows, result = validate_rows(dataset, incoming, known, existing)
        if rows:
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO export_records (dataset, record_key, value) VALUES (%s, %s, %s)",
                    [(dataset, row[FIELDS[dataset][0]], Jsonb(row)) for row in rows],
                )
    return result, rows


def counts():
    with connect() as db:
        present = dict(
            db.execute("SELECT dataset, count(*) FROM export_records GROUP BY dataset")
        )
    return {name: present.get(name, 0) for name in FIELDS}


def observations():
    with connect() as db:
        rows = db.execute(
            "SELECT dataset, value FROM export_records WHERE dataset IN ('runs', 'events')"
        )
        groups = {"runs": [], "events": []}
        for dataset, value in rows:
            groups[dataset].append(value)
    return groups["runs"], groups["events"]
