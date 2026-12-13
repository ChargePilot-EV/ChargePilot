"""Structured resolution generation helper for ChargePilot."""

from typing import Any, Dict, List


def generate_structured_resolution(
    category: str,
    priority: str,
    root_cause: str,
    diagnostic_result: Dict[str, Any],
    retrieved_articles: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build a structured resolution recommendation from ticket context,
    multi-source diagnostics, and retrieved EV knowledge articles.
    """
    evidence_sufficient = bool(diagnostic_result.get("evidence_sufficient"))
    payment_mismatch = bool(diagnostic_result.get("payment_energy_mismatch"))
    ocpp_status = diagnostic_result.get("ocpp_status", "Unknown")
    ocpp_error = diagnostic_result.get("ocpp_error_code", "Unknown")
    payment_amount = diagnostic_result.get("payment_amount_inr")
    energy_kwh = diagnostic_result.get("energy_delivered_kwh")

    recommended_steps: List[str] = []

    if not evidence_sufficient:
        recommended_steps = [
            "Do not assume a hardware or payment root cause; diagnostic evidence is incomplete.",
            "Verify the Charger ID, Charging Session ID, and Payment Transaction ID with the driver.",
            "Manually inspect the payment gateway settlement logs and OCPP station controller status.",
            "Escalate to an EV operations specialist for manual investigation before issuing any refund or reset.",
        ]
        driver_instructions = (
            "We could not automatically verify all charger, session, and payment records for your request. "
            "Your ticket has been escalated to an EV support specialist who will manually verify your "
            "transaction and session details and follow up shortly."
        )
        completeness = 0.45
        return {
            "recommended_steps": recommended_steps,
            "driver_instructions": driver_instructions,
            "resolution_completeness": completeness,
        }

    # Evidence is sufficient: build targeted steps
    if payment_mismatch:
        amt_label = f"INR {payment_amount:.2f}" if payment_amount is not None else "the captured amount"
        recommended_steps.append(
            f"Confirm payment-vs-energy mismatch ({amt_label} captured vs {energy_kwh} kWh delivered) "
            "and queue a simulated refund for human operator approval."
        )

    if ocpp_status.lower() in ("faulted", "unavailable"):
        if ocpp_error.lower() == "groundfailure":
            recommended_steps.append(
                "Mark connector bay OutOfService due to GroundFailure and dispatch field hardware technician."
            )
        else:
            recommended_steps.append(
                f"Recommend a simulated OCPP 1.6 Soft Reset for charger in '{ocpp_status}' state "
                "(requires human operator approval)."
            )

    if retrieved_articles:
        top_article = retrieved_articles[0]
        for step in top_article.get("steps", [])[:3]:
            if step not in recommended_steps:
                recommended_steps.append(step)

    if not recommended_steps:
        recommended_steps.append(
            f"Follow standard operating procedure for '{category}' ({priority}) and confirm resolution with driver."
        )

    # Driver-facing instructions
    if payment_mismatch and ocpp_status.lower() == "faulted":
        driver_instructions = (
            "Our diagnostics confirmed that your payment was captured while the charger reported a fault "
            "and delivered 0 kWh. A refund recommendation has been queued for operator approval (no real "
            "funds are moved in this simulated prototype). Please unplug safely and use an adjacent bay if available."
        )
    elif ocpp_error.lower() == "groundfailure":
        driver_instructions = (
            "For your safety, do not force the connector or retry this bay. Please press your vehicle "
            "unlock button twice to release the latch and move to another charger. Our maintenance team has been notified."
        )
    elif category == "Slow Charging":
        driver_instructions = (
            "Our telemetry indicates reduced charging power (likely thermal derating or power sharing). "
            "If possible, switch to an adjacent bay or allow the charger cabinet to cool."
        )
    else:
        driver_instructions = (
            f"We have analyzed your {category} report ({root_cause}). "
            "Our operations team is reviewing the recommended next steps and will update your ticket shortly."
        )

    # Heuristic completeness score in [0, 1]
    completeness = 0.40
    if len(recommended_steps) >= 3:
        completeness += 0.30
    elif len(recommended_steps) >= 1:
        completeness += 0.15
    if retrieved_articles:
        completeness += 0.20
    if driver_instructions:
        completeness += 0.10
    completeness = round(min(1.0, max(0.0, completeness)), 4)

    return {
        "recommended_steps": recommended_steps,
        "driver_instructions": driver_instructions,
        "resolution_completeness": completeness,
    }
