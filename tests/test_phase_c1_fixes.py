"""Regression tests for Phase C.1: BUG-C1, BUG-C2, BUG-C3, and bounded analytics caches."""

import json
import pytest

import acn_analytics
import acn_idle_analytics
from acn_analytics import MAX_CACHE_ENTRIES, get_acn_analytics
from acn_idle_analytics import get_deep_idle_analytics
from acn_ingestion import import_acn_dataset
from app import create_app
from classifier import train_and_save_model
from database import create_ticket, get_connection, init_db, list_tickets
from diagnostics import run_multi_source_diagnostics


@pytest.fixture
def c1_env(tmp_path):
    db_path = str(tmp_path / "c1.db")
    clf_path = str(tmp_path / "clf.joblib")
    init_db(db_path=db_path)
    train_and_save_model(model_path=clf_path)
    return {"db_path": db_path, "clf_path": clf_path, "tmp_path": tmp_path}


def test_bug_c1_malformed_payment_amounts(tmp_path):
    # 1. Valid captured payment
    d_valid = run_multi_source_diagnostics("CHG-BLR-101", "SES-9001", "TXN-5001")
    assert d_valid["payment_energy_mismatch"] is True
    assert "INR 500.00" in d_valid["findings_summary"]

    # 2. Captured payment with amount_inr=None, missing amount_inr, invalid string
    p_file = tmp_path / "payments.json"
    p_file.write_text(
        json.dumps(
            {
                "TXN-NONE": {"payment_status": "Captured", "amount_inr": None},
                "TXN-MISSING": {"payment_status": "Captured"},
                "TXN-BADSTR": {"payment_status": "Captured", "amount_inr": "not-a-number"},
            }
        ),
        encoding="utf-8",
    )
    for tx_id in ("TXN-NONE", "TXN-MISSING", "TXN-BADSTR"):
        res = run_multi_source_diagnostics(
            "CHG-BLR-101", "SES-9001", tx_id, payments_path=str(p_file)
        )
        assert res["payment_energy_mismatch"] is True
        assert res["payment_amount_inr"] is None
        assert "amount unverified" in res["findings_summary"]

    # 3. Missing payment record (not found)
    res_miss = run_multi_source_diagnostics("CHG-BLR-101", "SES-9001", "TXN-DOES-NOT-EXIST")
    assert res_miss["payment_found"] is False
    assert res_miss["payment_status"] == "Unverified"


def test_bug_c2_ticket_email_and_multi_field_search(c1_env):
    db_path = c1_env["db_path"]
    tid = create_ticket(
        driver_name="Karthik Nair",
        email="Karthik.Nair@EVDriver.in",
        charger_id="CHG-BLR-101",
        session_id="SES-9001",
        payment_tx_id="TXN-5001",
        issue_description="UPI payment captured but CCS2 charger faulted.",
        db_path=db_path,
    )

    for term in [
        "Karthik.Nair@EVDriver.in",
        "karthik.nair@evdriver.in",
        "evdriver.in",
        "KARTHIK",
        tid,
        "CHG-BLR-101",
        "CCS2 charger faulted",
    ]:
        rows = list_tickets(search=term, db_path=db_path)
        assert len(rows) == 1, f"Expected 1 result for search={term!r}"
        assert rows[0]["ticket_id"] == tid

    app = create_app(
        {"TESTING": True, "DATABASE_PATH": db_path, "MODEL_PATH": c1_env["clf_path"]}
    )
    client = app.test_client()
    assert b"Karthik Nair" in client.get("/tickets?search=karthik.nair%40evdriver.in").data
    assert b"Karthik Nair" in client.get("/dashboard?search=karthik.nair%40evdriver.in").data


def test_bug_c3_intake_max_length_boundaries(c1_env):
    db_path = c1_env["db_path"]
    app = create_app(
        {"TESTING": True, "DATABASE_PATH": db_path, "MODEL_PATH": c1_env["clf_path"]}
    )
    client = app.test_client()

    valid_base = {
        "driver_name": "A" * 120,
        "email": ("a" * 240) + "@evdriver.in",  # 252 chars <= 254
        "charger_id": "C" * 100,
        "session_id": "S" * 100,
        "payment_tx_id": "T" * 100,
        "issue_description": "Charging failed at station. " + ("x" * 1972),  # 2000 chars
    }
    assert len(valid_base["issue_description"]) == 2000

    # Exact max-length boundary -> accepted (302)
    r_ok = client.post("/submit-ticket", data=valid_base, follow_redirects=False)
    assert r_ok.status_code == 302
    assert len(list_tickets(db_path=db_path)) == 1

    # Exceeding each field by 1 char -> rejected (400) with 0 new tickets or audit logs
    oversized_cases = [
        ("driver_name", "A" * 121),
        ("email", ("a" * 243) + "@evdriver.in"),  # 255 chars
        ("charger_id", "C" * 101),
        ("session_id", "S" * 101),
        ("payment_tx_id", "T" * 101),
        ("issue_description", "Charging failed at station. " + ("x" * 1973)),  # 2001 chars
    ]
    for field, bad_val in oversized_cases:
        payload = {**valid_base, field: bad_val}
        r_bad = client.post("/submit-ticket", data=payload)
        assert r_bad.status_code == 400, f"Expected 400 for oversized {field}"
        assert b"must not exceed" in r_bad.data

    assert len(list_tickets(db_path=db_path)) == 1


def test_bounded_lru_analytics_caches_and_invalidation(tmp_path):
    acn_analytics._ANALYTICS_CACHE.clear()
    acn_idle_analytics._IDLE_CACHE.clear()

    # Create 10 distinct temp DBs -> caches must stay bounded at MAX_CACHE_ENTRIES (8)
    for i in range(10):
        db = str(tmp_path / f"db_{i}.db")
        f = tmp_path / f"acn_{i}.json"
        f.write_text(
            json.dumps(
                {
                    "_items": [
                        {
                            "sessionID": f"S-{i}-1",
                            "stationID": f"ST-{i}",
                            "connectionTime": "2024-01-10T16:00:00Z",
                            "doneChargingTime": "2024-01-10T17:00:00Z",
                            "disconnectTime": "2024-01-10T18:00:00Z",
                            "kWhDelivered": 10.0 + i,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        import_acn_dataset(str(f), is_synthetic_sample=False, db_path=db)
        a = get_acn_analytics(db_path=db)
        idle = get_deep_idle_analytics(db_path=db)
        assert a["overview"]["total_kwh"] == 10.0 + i
        assert idle["valid_idle_sessions"] == 1

    assert len(acn_analytics._ANALYTICS_CACHE) == MAX_CACHE_ENTRIES
    assert len(acn_idle_analytics._IDLE_CACHE) == MAX_CACHE_ENTRIES

    # First 2 DBs were evicted; DB 9 is cached (hit)
    first_key = (str(tmp_path / "db_0.db"), 1, 0, 1, "real")
    last_key = (str(tmp_path / "db_9.db"), 1, 0, 1, "real")
    assert first_key not in acn_analytics._ANALYTICS_CACHE
    assert last_key in acn_analytics._ANALYTICS_CACHE

    # New import into db_9 invalidates stale cache and returns updated totals
    db9 = str(tmp_path / "db_9.db")
    f9_extra = tmp_path / "acn_9_extra.json"
    f9_extra.write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "S-9-2",
                        "stationID": "ST-9",
                        "connectionTime": "2024-01-11T16:00:00Z",
                        "doneChargingTime": "2024-01-11T17:00:00Z",
                        "disconnectTime": "2024-01-11T18:00:00Z",
                        "kWhDelivered": 5.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    import_acn_dataset(str(f9_extra), is_synthetic_sample=False, db_path=db9)
    a9_updated = get_acn_analytics(db_path=db9)
    idle9_updated = get_deep_idle_analytics(db_path=db9)
    assert a9_updated["overview"]["total_sessions"] == 2
    assert a9_updated["overview"]["total_kwh"] == 24.0
    assert idle9_updated["valid_idle_sessions"] == 2
