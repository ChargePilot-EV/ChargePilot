"""ACN-Data (Caltech Adaptive Charging Network) JSON/CSV ingestion and validation module."""

import csv
import json
import math
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple

from database import get_connection, init_db, utc_now_iso

OFFICIAL_ACN_SOURCE_URL = "https://ev.caltech.edu/dataset.html"


def parse_acn_timestamp(raw_value: Any) -> Optional[datetime]:
    """
    Parse ACN-Data timestamps (RFC-2822 GMT, ISO-8601, or common SQL/CSV formats)
    into a timezone-aware UTC datetime. Returns None if invalid or empty.
    """
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None

    # 0. Fast-path for normalized UTC strings stored in SQLite
    if text.endswith(" UTC") and len(text) == 23:
        try:
            return datetime.strptime(text, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    # 1. Try ISO-8601 (handles 'Z' and '+00:00')
    try:
        iso_text = text.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    # 2. Try RFC-2822 (official ACN-Data API format, e.g. 'Wed, 25 Apr 2018 11:08:04 GMT')
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        pass

    # 3. Try common datetime formats
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S UTC"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue

    return None


def _format_utc(dt: Optional[datetime]) -> Optional[str]:
    """Format a UTC datetime as ISO-8601 string."""
    if dt is None:
        return None
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_kwh(raw_value: Any) -> Optional[float]:
    """Validate and parse kWhDelivered as a non-negative finite float."""
    if raw_value is None or str(raw_value).strip() == "":
        return None
    try:
        val = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return round(val, 4)


def _extract_records_from_json(payload: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Extract session records from official ACN-Data JSON structures:
    - {'_items': [...], '_meta': {...}, '_links': {...}}
    - [...] (raw list of session objects)
    - [{'_items': [...]}, ...] (paginated list of page objects)
    """
    meta_info: Dict[str, Any] = {"pages": 1, "has_next_page": False, "is_synthetic_sample": False}

    if isinstance(payload, dict):
        if isinstance(payload.get("_meta"), dict):
            meta = payload["_meta"]
            meta_info["total"] = meta.get("total")
            meta_info["max_results"] = meta.get("max_results")
            meta_info["is_synthetic_sample"] = bool(meta.get("is_synthetic_sample", False))
        if isinstance(payload.get("_links"), dict) and "next" in payload["_links"]:
            meta_info["has_next_page"] = True
        items = payload.get("_items")
        if isinstance(items, list):
            return items, meta_info
        raise ValueError("JSON object must contain an '_items' list of ACN session records.")

    if isinstance(payload, list):
        if payload and all(isinstance(el, dict) and "_items" in el for el in payload):
            combined: List[Dict[str, Any]] = []
            for page in payload:
                if isinstance(page.get("_items"), list):
                    combined.extend(page["_items"])
            meta_info["pages"] = len(payload)
            return combined, meta_info
        return payload, meta_info

    raise ValueError("Unsupported JSON structure for ACN-Data import.")


def load_raw_acn_records(file_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load raw records from a downloaded ACN-Data JSON or CSV file."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        with open(file_path, mode="r", encoding="utf-8") as f:
            payload = json.load(f)
        return _extract_records_from_json(payload)

    if ext == ".csv":
        with open(file_path, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = [dict(r) for r in reader]
        return rows, {"pages": 1, "has_next_page": False, "is_synthetic_sample": False}

    raise ValueError(f"Unsupported file extension '{ext}'. Use .json or .csv.")


def validate_and_normalize_record(
    raw: Dict[str, Any], row_index: int
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Validate a single ACN-Data record and normalize timestamps/numbers.
    Never invents missing values or modifies original measurements.
    Returns (normalized_record, error_info).
    """
    if not isinstance(raw, dict):
        return None, {"row": row_index, "session_id": None, "reason": "Record is not a JSON object."}

    session_id = str(raw.get("sessionID") or raw.get("session_id") or "").strip()
    station_id = str(raw.get("stationID") or raw.get("station_id") or "").strip()
    conn_raw = raw.get("connectionTime") if "connectionTime" in raw else raw.get("connection_time")
    kwh_raw = raw.get("kWhDelivered") if "kWhDelivered" in raw else raw.get("kwh_delivered")

    missing = []
    if not session_id:
        missing.append("sessionID")
    if not station_id:
        missing.append("stationID")
    if conn_raw is None or str(conn_raw).strip() == "":
        missing.append("connectionTime")
    if kwh_raw is None or str(kwh_raw).strip() == "":
        missing.append("kWhDelivered")

    if missing:
        return None, {
            "row": row_index,
            "session_id": session_id or None,
            "reason": f"Missing required field(s): {', '.join(missing)}.",
        }

    conn_dt = parse_acn_timestamp(conn_raw)
    if conn_dt is None:
        return None, {
            "row": row_index,
            "session_id": session_id,
            "reason": f"Invalid connectionTime timestamp: '{conn_raw}'.",
        }

    kwh_val = _parse_kwh(kwh_raw)
    if kwh_val is None:
        return None, {
            "row": row_index,
            "session_id": session_id,
            "reason": f"Invalid numeric kWhDelivered value: '{kwh_raw}'.",
        }

    disc_raw = raw.get("disconnectTime") if "disconnectTime" in raw else raw.get("disconnect_time")
    disc_dt: Optional[datetime] = None
    duration_minutes: Optional[float] = None
    if disc_raw is not None and str(disc_raw).strip() != "":
        disc_dt = parse_acn_timestamp(disc_raw)
        if disc_dt is None:
            return None, {
                "row": row_index,
                "session_id": session_id,
                "reason": f"Invalid disconnectTime timestamp: '{disc_raw}'.",
            }
        if disc_dt < conn_dt:
            return None, {
                "row": row_index,
                "session_id": session_id,
                "reason": "disconnectTime precedes connectionTime.",
            }
        duration_minutes = round((disc_dt - conn_dt).total_seconds() / 60.0, 2)

    done_raw = raw.get("doneChargingTime") if "doneChargingTime" in raw else raw.get("done_charging_time")
    done_dt: Optional[datetime] = None
    if done_raw is not None and str(done_raw).strip() != "":
        done_dt = parse_acn_timestamp(done_raw)
        if done_dt is None:
            return None, {
                "row": row_index,
                "session_id": session_id,
                "reason": f"Invalid doneChargingTime timestamp: '{done_raw}'.",
            }

    space_id = str(raw.get("spaceID") or raw.get("space_id") or "").strip() or None
    site_id = str(raw.get("siteID") or raw.get("site_id") or "").strip() or None
    tz_val = str(raw.get("timezone") or "").strip() or None
    raw_user = raw.get("userID") if "userID" in raw else raw.get("user_id")
    user_id = str(raw_user).strip() if raw_user is not None and str(raw_user).strip() != "" else None

    return {
        "session_id": session_id,
        "station_id": station_id,
        "space_id": space_id,
        "site_id": site_id,
        "connection_time": _format_utc(conn_dt),
        "disconnect_time": _format_utc(disc_dt),
        "done_charging_time": _format_utc(done_dt),
        "duration_minutes": duration_minutes,
        "kwh_delivered": kwh_val,
        "timezone": tz_val,
        "user_id": user_id,
    }, None


def import_acn_dataset(
    file_path: str,
    dataset_name: str = "Caltech ACN-Data",
    source_url: str = OFFICIAL_ACN_SOURCE_URL,
    is_synthetic_sample: Optional[bool] = None,
    source_file_name: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Parse, validate, deduplicate, and import an ACN-Data JSON or CSV file into SQLite.
    Preserves all existing ChargePilot tables and handles repeated imports safely.
    """
    init_db(db_path=db_path)
    raw_records, meta_info = load_raw_acn_records(file_path)

    synthetic_flag = (
        bool(is_synthetic_sample)
        if is_synthetic_sample is not None
        else bool(meta_info.get("is_synthetic_sample", False))
    )

    conn = get_connection(db_path)
    try:
        existing_ids = {
            row[0]
            for row in conn.execute("SELECT session_id FROM acn_sessions").fetchall()
        }

        seen_in_file = set()
        valid_rows: List[Dict[str, Any]] = []
        rejected_errors: List[Dict[str, Any]] = []
        duplicates_skipped = 0

        for idx, raw in enumerate(raw_records, start=1):
            normalized, err = validate_and_normalize_record(raw, idx)
            if err is not None:
                rejected_errors.append(err)
                continue

            sid = normalized["session_id"]
            if sid in seen_in_file or sid in existing_ids:
                duplicates_skipped += 1
                continue

            seen_in_file.add(sid)
            valid_rows.append(normalized)

        display_source_file = (
            os.path.basename(source_file_name)
            if source_file_name
            else os.path.basename(file_path)
        )
        now = utc_now_iso()
        cur = conn.execute(
            """
            INSERT INTO acn_dataset_imports (
                dataset_name, source_url, source_file, is_synthetic_sample,
                total_rows_read, records_imported, duplicates_skipped,
                invalid_skipped, error_summary_json, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_name,
                source_url,
                display_source_file,
                1 if synthetic_flag else 0,
                len(raw_records),
                len(valid_rows),
                duplicates_skipped,
                len(rejected_errors),
                json.dumps(rejected_errors[:25], ensure_ascii=False),
                now,
            ),
        )
        import_id = cur.lastrowid

        if valid_rows:
            conn.executemany(
                """
                INSERT INTO acn_sessions (
                    import_id, session_id, station_id, space_id, site_id,
                    connection_time, disconnect_time, done_charging_time,
                    duration_minutes, kwh_delivered, timezone, user_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        import_id,
                        rec["session_id"],
                        rec["station_id"],
                        rec["space_id"],
                        rec["site_id"],
                        rec["connection_time"],
                        rec["disconnect_time"],
                        rec["done_charging_time"],
                        rec["duration_minutes"],
                        rec["kwh_delivered"],
                        rec["timezone"],
                        rec.get("user_id"),
                        now,
                    )
                    for rec in valid_rows
                ],
            )

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    total_kwh = round(sum(r["kwh_delivered"] for r in valid_rows), 4)
    avg_kwh = round(total_kwh / len(valid_rows), 4) if valid_rows else 0.0

    return {
        "import_id": import_id,
        "dataset_name": dataset_name,
        "source_url": source_url,
        "source_file": display_source_file,
        "is_synthetic_sample": synthetic_flag,
        "total_rows_read": len(raw_records),
        "records_imported": len(valid_rows),
        "duplicates_skipped": duplicates_skipped,
        "invalid_skipped": len(rejected_errors),
        "rejected_errors": rejected_errors,
        "imported_total_kwh": total_kwh,
        "imported_avg_kwh": avg_kwh,
        "imported_at": now,
    }
