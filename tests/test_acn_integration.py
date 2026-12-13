"""Automated tests for Caltech ACN-Data ingestion, analytics, and dashboard integration."""

import csv
import json
import pytest

from acn_analytics import get_acn_analytics
from acn_ingestion import import_acn_dataset, parse_acn_timestamp
from app import create_app
from classifier import train_and_save_model
from database import create_ticket, init_db, list_tickets


@pytest.fixture
def acn_env(tmp_path):
    """Isolated SQLite DB and model path for ACN integration tests."""
    db_path = str(tmp_path / "test_acn.db")
    model_path = str(tmp_path / "test_clf.joblib")
    init_db(db_path=db_path)
    train_and_save_model(model_path=model_path)
    return {"db_path": db_path, "model_path": model_path, "tmp_path": tmp_path}


def test_empty_database_analytics(acn_env):
    analytics = get_acn_analytics(db_path=acn_env["db_path"])
    assert analytics["has_data"] is False
    assert analytics["total_sessions"] == 0
    assert analytics["total_kwh"] == 0.0
    assert analytics["avg_kwh"] == 0.0
    assert analytics["avg_duration_minutes"] == 0.0
    assert analytics["station_stats"] == []
    assert analytics["outlier_analysis"]["outliers"] == []


def test_timestamp_conversion_formats():
    dt_rfc = parse_acn_timestamp("Mon, 15 Jan 2024 08:15:00 GMT")
    dt_iso = parse_acn_timestamp("2024-01-15T08:15:00Z")
    assert dt_rfc is not None
    assert dt_iso is not None
    assert dt_rfc == dt_iso
    assert parse_acn_timestamp("not-a-date") is None
    assert parse_acn_timestamp("") is None


def test_json_import_and_repeated_duplicate_handling(acn_env):
    db_path = acn_env["db_path"]
    summary1 = import_acn_dataset(
        file_path="data/acn_sessions_sample.json",
        dataset_name="SYNTHETIC SAMPLE DATA",
        db_path=db_path,
    )
    assert summary1["records_imported"] == 12
    assert summary1["duplicates_skipped"] == 0
    assert summary1["invalid_skipped"] == 0
    assert summary1["is_synthetic_sample"] is True

    # Re-importing the exact same file skips all 12 as duplicates
    summary2 = import_acn_dataset(
        file_path="data/acn_sessions_sample.json",
        dataset_name="SYNTHETIC SAMPLE DATA",
        db_path=db_path,
    )
    assert summary2["records_imported"] == 0
    assert summary2["duplicates_skipped"] == 12


def test_csv_import_and_invalid_or_missing_records(acn_env):
    db_path = acn_env["db_path"]
    csv_file = acn_env["tmp_path"] / "acn_export.csv"
    rows = [
        # Valid row (duration = 120.0 min)
        {
            "sessionID": "ACN-CSV-001",
            "stationID": "CA-100",
            "connectionTime": "2024-02-01T10:00:00Z",
            "disconnectTime": "2024-02-01T12:00:00Z",
            "kWhDelivered": "14.5",
        },
        # Duplicate in same file
        {
            "sessionID": "ACN-CSV-001",
            "stationID": "CA-100",
            "connectionTime": "2024-02-01T10:00:00Z",
            "disconnectTime": "2024-02-01T12:00:00Z",
            "kWhDelivered": "14.5",
        },
        # Missing stationID
        {
            "sessionID": "ACN-CSV-002",
            "stationID": "",
            "connectionTime": "2024-02-01T10:00:00Z",
            "disconnectTime": "2024-02-01T11:00:00Z",
            "kWhDelivered": "10.0",
        },
        # Invalid negative kWhDelivered
        {
            "sessionID": "ACN-CSV-003",
            "stationID": "CA-101",
            "connectionTime": "2024-02-01T10:00:00Z",
            "disconnectTime": "2024-02-01T11:00:00Z",
            "kWhDelivered": "-5.2",
        },
        # Invalid timestamp order (disconnect < connection)
        {
            "sessionID": "ACN-CSV-004",
            "stationID": "CA-101",
            "connectionTime": "2024-02-01T12:00:00Z",
            "disconnectTime": "2024-02-01T10:00:00Z",
            "kWhDelivered": "8.0",
        },
    ]
    with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = import_acn_dataset(str(csv_file), dataset_name="Test CSV", db_path=db_path)
    assert summary["total_rows_read"] == 5
    assert summary["records_imported"] == 1
    assert summary["duplicates_skipped"] == 1
    assert summary["invalid_skipped"] == 3
    assert len(summary["rejected_errors"]) == 3

    analytics = get_acn_analytics(db_path=db_path)
    assert analytics["total_sessions"] == 1
    assert analytics["total_kwh"] == 14.5
    assert analytics["avg_duration_minutes"] == 120.0


def test_analytics_and_outlier_detection(acn_env):
    db_path = acn_env["db_path"]
    import_acn_dataset("data/acn_sessions_sample.json", db_path=db_path)

    analytics = get_acn_analytics(db_path=db_path)
    assert analytics["has_data"] is True
    assert analytics["total_sessions"] == 12
    assert analytics["total_kwh"] == 181.22
    assert analytics["avg_kwh"] == 15.1
    assert analytics["avg_duration_minutes"] > 0
    assert len(analytics["station_stats"]) == 4
    assert len(analytics["daily_activity"]) == 6

    # SYN-ACN-2024-0007 has 54.90 kWh and should be detected as High Energy Outlier by 1.5x IQR
    outlier_ids = [o["session_id"] for o in analytics["outlier_analysis"]["outliers"]]
    assert "SYN-ACN-2024-0007" in outlier_ids


def test_existing_tickets_preserved_and_dashboard_renders(acn_env):
    db_path = acn_env["db_path"]
    # Create an existing ChargePilot ticket before ACN import
    tid = create_ticket(
        driver_name="Preserved Driver",
        email="preserved@evdriver.in",
        charger_id="CHG-BLR-101",
        session_id="SES-9001",
        payment_tx_id="TXN-5001",
        issue_description="Charger faulted after UPI payment.",
        db_path=db_path,
    )

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": acn_env["model_path"],
        }
    )
    client = app.test_client()

    # Empty ACN dashboard renders cleanly
    r_empty = client.get("/dashboard")
    assert r_empty.status_code == 200
    assert b"REAL-WORLD CHARGING ANALYTICS | CALTECH ACN-DATA" in r_empty.data

    # Import synthetic sample via POST /acn/import
    r_imp = client.post("/acn/import", data={"use_sample": "1"}, follow_redirects=True)
    assert r_imp.status_code == 200
    assert b"181.22" in r_imp.data

    # Verify API endpoint
    r_api = client.get("/api/acn-analytics")
    assert r_api.status_code == 200
    assert r_api.get_json()["total_sessions"] == 12

    # Verify existing ticket table was NOT touched or reset
    existing = list_tickets(db_path=db_path)
    assert len(existing) == 1
    assert existing[0]["ticket_id"] == tid


def test_acn_upload_preserves_filename_duplicates_and_invalid_files(acn_env):
    import io

    db_path = acn_env["db_path"]
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": acn_env["model_path"],
        }
    )
    client = app.test_client()

    payload = json.dumps(
        {
            "_items": [
                {
                    "sessionID": "ACN-UP-101",
                    "stationID": "2-39-138-29",
                    "connectionTime": "Tue, 01 Jan 2019 03:45:49 GMT",
                    "disconnectTime": "Tue, 01 Jan 2019 05:45:49 GMT",
                    "kWhDelivered": 12.5,
                }
            ]
        }
    ).encode("utf-8")

    # 1. Successful multipart upload preserves original filename
    r_ok = client.post(
        "/acn/import",
        data={
            "acn_file": (io.BytesIO(payload), "my_caltech_export.json"),
            "dataset_name": "Caltech ACN-Data",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_ok.status_code == 200
    assert b"my_caltech_export.json" in r_ok.data
    assert b"1 imported" in r_ok.data

    analytics = client.get("/api/acn-analytics").get_json()
    assert analytics["latest_import"]["source_file"] == "my_caltech_export.json"
    assert analytics["latest_import"]["is_synthetic_sample"] == 0

    # 2. Duplicate upload reports 0 imported, 1 duplicate skipped
    r_dup = client.post(
        "/acn/import",
        data={
            "acn_file": (io.BytesIO(payload), "my_caltech_export.json"),
            "dataset_name": "Caltech ACN-Data",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_dup.status_code == 200
    assert b"0 imported, 1 duplicates skipped" in r_dup.data

    # 3. Unsupported extension returns clear error inside ACN section
    r_bad_ext = client.post(
        "/acn/import",
        data={"acn_file": (io.BytesIO(b"hello"), "bad_file.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_bad_ext.status_code == 200
    assert b"Unsupported file format" in r_bad_ext.data

    # 4. Malformed JSON returns clear error inside ACN section
    r_bad_json = client.post(
        "/acn/import",
        data={"acn_file": (io.BytesIO(b"{not valid json"), "broken.json")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_bad_json.status_code == 200
    assert b"ACN-Data import failed" in r_bad_json.data


def test_phase1_six_analytics_features_and_real_vs_synthetic(acn_env):
    db_path = acn_env["db_path"]

    # 1. Import synthetic sample first
    import_acn_dataset(
        "data/acn_sessions_sample.json",
        dataset_name="SYNTHETIC SAMPLE DATA",
        is_synthetic_sample=True,
        db_path=db_path,
    )
    fallback = get_acn_analytics(db_path=db_path)
    assert fallback["data_scope"] == "Synthetic Sample Data (Fallback)"
    assert fallback["synthetic_session_count"] == 12
    assert fallback["real_session_count"] == 0

    # 2. Import real-marked ACN export with null userIDs, missing/negative idle, and PST timezone
    real_file = acn_env["tmp_path"] / "real_acn.json"
    real_payload = {
        "_items": [
            {
                "sessionID": "REAL-001",
                "stationID": "ST-A",
                "spaceID": "SP-1",
                "userID": "U-1",
                # 16:00 UTC == 08:00 PST (America/Los_Angeles in Jan)
                "connectionTime": "2024-01-15T16:00:00Z",
                "doneChargingTime": "2024-01-15T17:00:00Z",
                "disconnectTime": "2024-01-15T17:30:00Z",
                "kWhDelivered": 10.0,
                "timezone": "America/Los_Angeles",
            },
            {
                "sessionID": "REAL-002",
                "stationID": "ST-A",
                "spaceID": "SP-1",
                "userID": None,  # missing userID
                "connectionTime": "2024-01-15T16:30:00Z",
                "doneChargingTime": "2024-01-15T17:30:00Z",
                # Long idle: 180 min
                "disconnectTime": "2024-01-15T20:30:00Z",
                "kWhDelivered": 12.0,
                "timezone": "America/Los_Angeles",
            },
            {
                "sessionID": "REAL-003",
                "stationID": "ST-B",
                "spaceID": "SP-2",
                "userID": "U-2",
                "connectionTime": "2024-01-16T18:00:00Z",
                # Negative idle edge case (doneChargingTime > disconnectTime) -> excluded from idle
                "doneChargingTime": "2024-01-16T20:00:00Z",
                "disconnectTime": "2024-01-16T19:00:00Z",
                "kWhDelivered": 14.0,
                "timezone": "America/Los_Angeles",
            },
            {
                "sessionID": "REAL-004",
                "stationID": "ST-C",
                "spaceID": "SP-3",
                "userID": "",  # empty -> treated as missing
                "connectionTime": "2024-02-01T19:00:00Z",
                "doneChargingTime": None,  # missing doneChargingTime -> excluded from active & idle
                "disconnectTime": "2024-02-01T21:00:00Z",
                "kWhDelivered": 16.0,
                "timezone": "America/Los_Angeles",
            },
            {
                "sessionID": "REAL-005",
                "stationID": "ST-D",
                "spaceID": "SP-4",
                "userID": "U-3",
                "connectionTime": "2024-02-02T16:15:00Z",
                "doneChargingTime": "2024-02-02T17:15:00Z",
                "disconnectTime": "2024-02-03T01:15:00Z",  # 480 min idle -> outlier
                "kWhDelivered": 60.0,  # energy outlier
                "timezone": "America/Los_Angeles",
            },
        ]
    }
    real_file.write_text(json.dumps(real_payload), encoding="utf-8")

    import_acn_dataset(
        str(real_file),
        dataset_name="Caltech ACN-Data",
        is_synthetic_sample=False,
        db_path=db_path,
    )

    analytics = get_acn_analytics(db_path=db_path)
    # Primary analytics must use ONLY the 5 real records, ignoring the 12 synthetic ones
    assert analytics["data_scope"] == "Real Caltech ACN-Data"
    assert analytics["real_session_count"] == 5
    assert analytics["synthetic_session_count"] == 12
    assert analytics["overview"]["total_sessions"] == 5
    assert analytics["overview"]["median_kwh"] == 14.0
    assert analytics["overview"]["unique_stations"] == 4
    assert analytics["overview"]["unique_spaces"] == 4
    assert analytics["overview"]["unique_users"] == 3
    assert analytics["overview"]["missing_user_count"] == 2

    # Station rankings: ST-A leads by volume (2), ST-D leads by energy (60.0)
    assert analytics["top_stations_by_volume"][0]["station_id"] == "ST-A"
    assert analytics["top_stations_by_energy"][0]["station_id"] == "ST-D"

    # Duration & Idle (REAL-003 negative idle and REAL-004 missing doneChargingTime excluded -> 3 valid idle)
    assert analytics["duration_analysis"]["valid_connection_sessions"] == 5
    assert analytics["duration_analysis"]["valid_active_sessions"] == 4
    assert analytics["idle_analysis"]["valid_idle_sessions"] == 3
    assert analytics["idle_analysis"]["excluded_missing_or_negative"] == 2
    assert analytics["idle_analysis"]["long_idle_count"] == 2  # REAL-002 (180m) & REAL-005 (480m)

    # Timezone-aware peak hour: 3 sessions at 16:xx UTC -> 08:00 PST
    assert analytics["peak_hour_analysis"]["peak_hour"]["hour"] == 8
    assert analytics["peak_hour_analysis"]["peak_hour"]["sessions"] == 3
    assert len(analytics["peak_hour_analysis"]["monthly_activity"]) == 2

    # IQR anomalies: REAL-005 flagged for energy (60.0 kWh) and duration (540 min)
    assert "REAL-005" in analytics["anomalies"]["energy"]["all_outlier_session_ids"]
    assert "REAL-005" in analytics["anomalies"]["duration"]["all_outlier_session_ids"]
