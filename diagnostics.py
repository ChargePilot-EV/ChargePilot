"""Multi-source diagnostic engine (simulated OCPP 1.6, session telemetry, and payments)."""

import json
import math
from typing import Any, Dict, List, Optional

from config import Config


def _load_json_fixture(path: str) -> Dict[str, Any]:
    """Load a JSON fixture file, returning an empty dict if missing or malformed."""
    try:
        with open(path, mode="r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def fetch_ocpp_charger_logs(
    charger_id: str, ocpp_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Simulated connector: fetch OCPP 1.6 charger logs for a given charger_id.
    Does not connect to real OCPP hardware.
    """
    data = _load_json_fixture(ocpp_path or Config.OCPP_LOGS_PATH)
    key = (charger_id or "").strip().upper()
    record = data.get(key)
    if not record:
        return {
            "found": False,
            "simulated": True,
            "charger_id": key,
            "ocpp_status": "Unknown",
            "error_code": "NotFound",
            "heartbeat_status": "Unknown",
            "note": f"Simulated OCPP 1.6 log record not found for charger '{key}'.",
        }
    return {
        "found": True,
        "simulated": True,
        **record,
    }


def fetch_charging_session_telemetry(
    session_id: str, sessions_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Simulated connector: fetch charging session telemetry for a given session_id.
    Does not connect to real charging station telemetry.
    """
    data = _load_json_fixture(sessions_path or Config.SESSIONS_PATH)
    key = (session_id or "").strip().upper()
    record = data.get(key)
    if not record:
        return {
            "found": False,
            "simulated": True,
            "session_id": key,
            "session_status": "Unknown",
            "energy_delivered_kwh": None,
            "note": f"Simulated session telemetry not found for session '{key}'.",
        }
    return {
        "found": True,
        "simulated": True,
        **record,
    }


def fetch_payment_transaction_record(
    payment_tx_id: str, payments_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Simulated connector: fetch payment transaction record for a given payment_tx_id.
    Does not connect to a real payment gateway.
    """
    data = _load_json_fixture(payments_path or Config.PAYMENTS_PATH)
    key = (payment_tx_id or "").strip().upper()
    record = data.get(key)
    if not record:
        return {
            "found": False,
            "simulated": True,
            "payment_tx_id": key,
            "payment_status": "Unverified",
            "amount_inr": None,
            "note": f"Simulated payment record not found for transaction '{key}'.",
        }
    return {
        "found": True,
        "simulated": True,
        **record,
    }


def run_multi_source_diagnostics(
    charger_id: str,
    session_id: str,
    payment_tx_id: str,
    ocpp_path: Optional[str] = None,
    sessions_path: Optional[str] = None,
    payments_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Cross-check simulated OCPP 1.6 charger logs, session telemetry, and payment records.
    Detects mismatches, faults, and whether diagnostic evidence is sufficient.
    """
    ocpp = fetch_ocpp_charger_logs(charger_id, ocpp_path)
    session = fetch_charging_session_telemetry(session_id, sessions_path)
    payment = fetch_payment_transaction_record(payment_tx_id, payments_path)

    sources_found = sum(
        [1 if ocpp["found"] else 0, 1 if session["found"] else 0, 1 if payment["found"] else 0]
    )

    req_charger = (charger_id or "").strip().upper()
    req_session = (session_id or "").strip().upper()
    req_payment = (payment_tx_id or "").strip().upper()
    cross_mismatches: List[str] = []

    if session["found"]:
        ses_charger = str(session.get("charger_id") or "").strip().upper()
        if ses_charger and req_charger and ses_charger != req_charger:
            cross_mismatches.append(
                f"Session '{req_session}' belongs to charger '{ses_charger}', not '{req_charger}'."
            )

    if payment["found"]:
        pay_session = str(payment.get("session_id") or "").strip().upper()
        if pay_session and req_session and pay_session != req_session:
            cross_mismatches.append(
                f"Payment '{req_payment}' belongs to session '{pay_session}', not '{req_session}'."
            )

    cross_source_mismatch = len(cross_mismatches) > 0
    evidence_sufficient = (sources_found >= 2) and (not cross_source_mismatch)

    ocpp_status = ocpp.get("ocpp_status", "Unknown")
    ocpp_error_code = ocpp.get("error_code", "Unknown")
    session_status = session.get("session_status", "Unknown")
    energy_kwh = session.get("energy_delivered_kwh")
    billed_kwh = session.get("billed_kwh")
    payment_status = str(payment.get("payment_status") or "Unverified")
    raw_amount = payment.get("amount_inr")
    payment_amount: Optional[float] = None
    if raw_amount is not None and str(raw_amount).strip() != "":
        try:
            parsed_amt = float(raw_amount)
            if math.isfinite(parsed_amt):
                payment_amount = parsed_amt
        except (TypeError, ValueError):
            payment_amount = None

    amt_label = (
        f"INR {payment_amount:.2f}" if payment_amount is not None else "amount unverified"
    )

    flags: List[str] = []

    # Check payment vs energy mismatch
    payment_captured = payment_status.lower() == "captured"
    zero_or_failed_energy = (
        (energy_kwh is not None and energy_kwh == 0.0)
        or session_status.lower() in ("failed", "aborted")
    )
    meter_overbill = (
        billed_kwh is not None
        and energy_kwh is not None
        and billed_kwh > energy_kwh + 0.5
    )

    payment_energy_mismatch = False if cross_source_mismatch else bool(
        (payment_captured and zero_or_failed_energy) or meter_overbill
    )

    if cross_source_mismatch:
        flags.append(f"CROSS_SOURCE_MISMATCH: {' '.join(cross_mismatches)}")
    elif payment_captured and energy_kwh == 0.0:
        flags.append(
            f"CRITICAL MISMATCH: Payment ({amt_label}) was captured, "
            f"but session delivered 0.0 kWh (Session Status: {session_status})."
        )
    elif payment_captured and session_status.lower() in ("failed", "aborted"):
        flags.append(
            f"MISMATCH: Payment ({amt_label}) captured while session {session_status} "
            f"after delivering {energy_kwh} kWh."
        )
    elif meter_overbill:
        flags.append(
            f"ENERGY MISMATCH: Billed {billed_kwh} kWh vs {energy_kwh} kWh delivered."
        )

    if ocpp_status.lower() == "faulted":
        flags.append(
            f"CHARGER FAULT: OCPP 1.6 reports Faulted ({ocpp_error_code})."
        )
    elif ocpp_status.lower() == "unavailable" or ocpp.get("heartbeat_status", "").lower() == "offline":
        flags.append(
            f"CHARGER OFFLINE: OCPP 1.6 reports {ocpp_status} ({ocpp_error_code})."
        )
    elif ocpp_error_code == "HighTemperature":
        flags.append(
            "THERMAL DERATING: Charger output throttled due to HighTemperature."
        )

    if not evidence_sufficient and not cross_source_mismatch:
        flags.append(
            f"INSUFFICIENT EVIDENCE: Only {sources_found}/3 simulated diagnostic sources returned records."
        )

    if flags:
        findings_summary = " | ".join(flags)
    else:
        findings_summary = (
            f"Simulated cross-check passed ({sources_found}/3 sources found): "
            f"Charger {ocpp_status}, Session {session_status} ({energy_kwh} kWh), "
            f"Payment {payment_status}."
        )

    return {
        "simulated_notice": "All diagnostic data is from simulated local JSON fixtures.",
        "sources_found": sources_found,
        "evidence_sufficient": evidence_sufficient,
        "ocpp_found": ocpp["found"],
        "session_found": session["found"],
        "payment_found": payment["found"],
        "ocpp_status": ocpp_status,
        "ocpp_error_code": ocpp_error_code,
        "heartbeat_status": ocpp.get("heartbeat_status", "Unknown"),
        "session_status": session_status,
        "energy_delivered_kwh": energy_kwh,
        "billed_kwh": billed_kwh,
        "payment_status": payment_status,
        "payment_amount_inr": payment_amount,
        "payment_energy_mismatch": payment_energy_mismatch,
        "cross_source_mismatch": cross_source_mismatch,
        "cross_source_details": cross_mismatches,
        "flags": flags,
        "findings_summary": findings_summary,
        "ocpp_record": ocpp,
        "session_record": session,
        "payment_record": payment,
    }
