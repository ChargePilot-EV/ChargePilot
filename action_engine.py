"""Rule-based simulated action engine with mandatory human approval for sensitive actions."""

from typing import Any, Dict, List, Optional

from audit import log_audit_event
from database import get_connection, save_action, update_action_approval, update_ticket_status


def determine_and_record_actions(
    ticket_id: str,
    category: str,
    diagnostic_result: Dict[str, Any],
    escalated: bool,
    escalation_reason: str,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate diagnostic findings and escalation state to generate simulated actions.

    Safety policy:
    - Never execute real refunds or real OCPP charger commands.
    - Sensitive actions (refunds, remote charger resets) ALWAYS require human approval.
    """
    planned_actions: List[Dict[str, Any]] = []

    payment_status = (diagnostic_result.get("payment_status") or "").lower()
    payment_amount = diagnostic_result.get("payment_amount_inr")
    payment_mismatch = bool(diagnostic_result.get("payment_energy_mismatch"))
    ocpp_status = (diagnostic_result.get("ocpp_status") or "").lower()
    ocpp_error = (diagnostic_result.get("ocpp_error_code") or "").lower()
    evidence_sufficient = bool(diagnostic_result.get("evidence_sufficient"))

    # 1. Refund recommendation (sensitive -> requires human approval)
    if evidence_sufficient and (
        payment_mismatch or (category == "Refund Request" and payment_status == "captured")
    ):
        amount_str = f"INR {payment_amount:.2f}" if payment_amount is not None else "verified amount"
        planned_actions.append(
            {
                "action_type": "RECOMMEND_REFUND",
                "action_label": f"[SIMULATED] Recommend Payment Refund ({amount_str})",
                "is_simulated": True,
                "requires_approval": True,
                "approval_status": "Pending",
                "operator_note": (
                    "Requires human operator approval. No real payment gateway refund is executed."
                ),
            }
        )

    # 2. Remote charger reset recommendation (sensitive -> requires human approval)
    if evidence_sufficient and ocpp_status in ("faulted", "unavailable") and ocpp_error != "groundfailure":
        planned_actions.append(
            {
                "action_type": "RECOMMEND_CHARGER_RESET",
                "action_label": "[SIMULATED] Recommend Remote OCPP 1.6 Soft Reset",
                "is_simulated": True,
                "requires_approval": True,
                "approval_status": "Pending",
                "operator_note": (
                    "Requires human operator approval before sending simulated OCPP Reset.req."
                ),
            }
        )

    # 3. Driver troubleshooting / safety instructions (non-sensitive)
    planned_actions.append(
        {
            "action_type": "DRIVER_INSTRUCTIONS",
            "action_label": "[SIMULATED] Provide Driver Troubleshooting & Safety Guidance",
            "is_simulated": True,
            "requires_approval": False,
            "approval_status": "Not Required",
            "operator_note": "Standard driver-facing guidance prepared from EV SOPs.",
        }
    )

    # 4. Operator escalation action if escalated
    if escalated:
        planned_actions.append(
            {
                "action_type": "ESCALATE_OPERATOR",
                "action_label": "[SIMULATED] Escalate Ticket to Human EV Operations Specialist",
                "is_simulated": True,
                "requires_approval": False,
                "approval_status": "Not Required",
                "operator_note": escalation_reason,
            }
        )

    recorded: List[Dict[str, Any]] = []
    for act in planned_actions:
        action_id = save_action(
            ticket_id=ticket_id,
            action_type=act["action_type"],
            action_label=act["action_label"],
            is_simulated=act["is_simulated"],
            requires_approval=act["requires_approval"],
            approval_status=act["approval_status"],
            operator_note=act["operator_note"],
            db_path=db_path,
        )
        act_record = {"id": action_id, **act}
        recorded.append(act_record)

        log_audit_event(
            ticket_id=ticket_id,
            event_type="ACTION_RECOMMENDED",
            actor="ActionEngine",
            details=f"{act['action_label']} (Approval Required: {act['requires_approval']})",
            metadata={"action_id": action_id, "action_type": act["action_type"]},
            db_path=db_path,
        )

    return recorded


def process_operator_decision(
    action_id: int,
    decision: str,
    operator_name: str = "EV Operations Lead",
    note: str = "",
    db_path: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Approve or reject a pending sensitive action and record the decision in the audit log.
    """
    normalized = decision.strip().lower()
    if normalized not in ("approve", "approved", "reject", "rejected"):
        raise ValueError("Decision must be 'Approve' or 'Reject'.")

    # Idempotency guard: prevent duplicate approval/rejection audit logs
    conn_check = get_connection(db_path)
    try:
        existing_row = conn_check.execute(
            "SELECT * FROM actions WHERE id = ?", (action_id,)
        ).fetchone()
    finally:
        conn_check.close()

    if not existing_row:
        return None
    if not existing_row["requires_approval"]:
        raise ValueError("Action does not require human approval.")
    if existing_row["approval_status"] in ("Approved", "Rejected"):
        return dict(existing_row)

    new_status = "Approved" if normalized.startswith("approve") else "Rejected"
    updated = update_action_approval(
        action_id=action_id,
        approval_status=new_status,
        approved_by=operator_name.strip() or "EV Operations Lead",
        operator_note=note.strip(),
        db_path=db_path,
    )
    if not updated:
        return None

    ticket_id = updated["ticket_id"]
    event_type = "ACTION_APPROVED" if new_status == "Approved" else "ACTION_REJECTED"
    sim_suffix = (
        " [SIMULATED EXECUTION: No real financial or OCPP hardware command was sent.]"
        if new_status == "Approved"
        else ""
    )
    log_audit_event(
        ticket_id=ticket_id,
        event_type=event_type,
        actor=operator_name.strip() or "EV Operations Lead",
        details=f"{updated['action_label']} -> {new_status}.{sim_suffix}",
        metadata={
            "action_id": action_id,
            "note": note.strip(),
            **({"idempotency_key": idempotency_key} if idempotency_key else {}),
        },
        db_path=db_path,
    )

    # Recalculate ticket status from the complete set of approval-required actions (order-independent)
    conn = get_connection(db_path)
    try:
        counts = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN approval_status = 'Pending' THEN 1 ELSE 0 END), 0) AS pending_cnt,
                COALESCE(SUM(CASE WHEN approval_status = 'Approved' THEN 1 ELSE 0 END), 0) AS approved_cnt
            FROM actions
            WHERE ticket_id = ? AND requires_approval = 1
            """,
            (ticket_id,),
        ).fetchone()
        pending_cnt = counts["pending_cnt"]
        approved_cnt = counts["approved_cnt"]
        ticket_row = conn.execute(
            "SELECT status, escalated FROM tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
    finally:
        conn.close()

    if ticket_row and pending_cnt == 0 and ticket_row["status"] == "Pending Approval":
        next_status = "Resolved" if approved_cnt > 0 else "In Review"
        update_ticket_status(ticket_id, next_status, db_path=db_path)
        log_audit_event(
            ticket_id=ticket_id,
            event_type="TICKET_RESOLVED" if next_status == "Resolved" else "APPROVALS_REVIEWED",
            actor=operator_name.strip() or "EV Operations Lead",
            details=f"All required human approvals reviewed; ticket status updated to {next_status}.",
            db_path=db_path,
        )

    return updated
