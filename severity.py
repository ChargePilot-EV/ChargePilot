"""Rule-based priority (P1-P4) assignment engine for EV charging support tickets."""

from typing import Any, Dict, Optional

PRIORITY_LABELS = {
    "P1": "Critical",
    "P2": "High",
    "P3": "Medium",
    "P4": "Low",
}

CRITICAL_KEYWORDS = [
    "stranded",
    "highway",
    "0% battery",
    "zero battery",
    "sparks",
    "smoke",
    "burning",
    "fire",
    "shock",
    "stuck in my car",
    "cannot unplug",
    "gun stuck",
    "emergency",
    "0 kwh",
    "zero kwh",
]

HIGH_KEYWORDS = [
    "interrupted",
    "aborted",
    "repeated",
    "multiple times",
    "faulted",
    "offline",
    "failed to start",
    "double charge",
    "debited twice",
    "payment captured",
    "deducted",
    "authentication",
    "rfid rejected",
    "unauthorized",
    "idtag",
]

MEDIUM_KEYWORDS = [
    "slow charging",
    "throttled",
    "derated",
    "refund",
    "mismatch",
    "discrepancy",
    "overbilled",
]


def assign_priority(
    issue_description: str,
    category: str,
    diagnostic_result: Optional[Dict[str, Any]] = None,
    classification_confidence: Optional[float] = None,
) -> Dict[str, str]:
    """
    Assign ticket priority (P1-P4) using clear, auditable EV support rules.

    P1 - Critical: Driver stranded, payment captured but charging unavailable,
                   safety hazard, or faulted charger with failed/0 kWh session.
    P2 - High:     Charging session interrupted, repeated charger failure, or
                   charger offline / connector failure without P1 critical triggers.
    P3 - Medium:   Slow charging, partial service issues, or payment/refund queries
                   without immediate disruption.
    P4 - Low:      General queries and non-urgent requests.
    """
    text = (issue_description or "").lower()
    diag = diagnostic_result or {}

    payment_energy_mismatch = bool(diag.get("payment_energy_mismatch"))
    ocpp_status = (diag.get("ocpp_status") or "").lower()
    session_status = (diag.get("session_status") or "").lower()
    payment_status = (diag.get("payment_status") or "").lower()
    energy_kwh = diag.get("energy_delivered_kwh")

    # P1: Critical checks
    if payment_energy_mismatch:
        return {
            "priority": "P1",
            "priority_label": PRIORITY_LABELS["P1"],
            "reason": (
                "Payment was captured but charging delivered 0 kWh or session failed "
                "(payment-vs-energy mismatch detected)."
            ),
        }

    if payment_status == "captured" and (
        session_status == "failed" or (energy_kwh is not None and energy_kwh == 0)
    ):
        return {
            "priority": "P1",
            "priority_label": PRIORITY_LABELS["P1"],
            "reason": "Payment captured while charging session failed with 0 kWh delivered.",
        }

    if ocpp_status == "faulted" and session_status == "failed":
        return {
            "priority": "P1",
            "priority_label": PRIORITY_LABELS["P1"],
            "reason": "Charger is Faulted and charging session Failed, causing immediate service disruption.",
        }

    for kw in CRITICAL_KEYWORDS:
        if kw in text:
            return {
                "priority": "P1",
                "priority_label": PRIORITY_LABELS["P1"],
                "reason": f"Critical disruption or safety/stranded indicator detected ('{kw}').",
            }

    # Guard: when diagnostic evidence is explicitly insufficient (and no P1 critical trigger fired),
    # do not assign an unjustified High (P2) priority solely from an unverified category guess.
    if diag.get("evidence_sufficient") is False:
        return {
            "priority": "P3",
            "priority_label": PRIORITY_LABELS["P3"],
            "reason": (
                "Diagnostic evidence is insufficient; assigned Medium (P3) pending "
                "human operator verification."
            ),
        }

    # P2: High checks
    if category in (
        "Charging Session Failure",
        "Charger Offline",
        "Connector or Charging Failure",
        "Payment Failure",
        "Authentication Failure",
    ):
        return {
            "priority": "P2",
            "priority_label": PRIORITY_LABELS["P2"],
            "reason": f"Category '{category}' represents an active charging or payment disruption.",
        }

    for kw in HIGH_KEYWORDS:
        if kw in text:
            return {
                "priority": "P2",
                "priority_label": PRIORITY_LABELS["P2"],
                "reason": f"High-severity operational keyword detected ('{kw}').",
            }

    # P3: Medium checks
    if category in ("Slow Charging", "Energy Mismatch", "Refund Request"):
        return {
            "priority": "P3",
            "priority_label": PRIORITY_LABELS["P3"],
            "reason": f"Category '{category}' indicates partial service degradation or post-session billing query.",
        }

    for kw in MEDIUM_KEYWORDS:
        if kw in text:
            return {
                "priority": "P3",
                "priority_label": PRIORITY_LABELS["P3"],
                "reason": f"Medium-severity keyword detected ('{kw}').",
            }

    # Guard: uncertain ML classification should not silently default to Low (P4)
    if classification_confidence is not None and float(classification_confidence) < 0.30:
        return {
            "priority": "P3",
            "priority_label": PRIORITY_LABELS["P3"],
            "reason": (
                f"Low ML classification confidence ({float(classification_confidence):.2f}); "
                "assigned Medium (P3) pending human verification rather than Low (P4)."
            ),
        }

    # P4: Low default
    return {
        "priority": "P4",
        "priority_label": PRIORITY_LABELS["P4"],
        "reason": "General EV support inquiry with no immediate charging disruption.",
    }
