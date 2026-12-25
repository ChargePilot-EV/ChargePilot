"""Modular 5-agent architecture and orchestrator for ChargePilot EV Ticket Resolution."""

from typing import Any, Dict, List, Optional

import time
from milestone4 import record_triage
from action_engine import determine_and_record_actions
from audit import log_audit_event
from charging_optimizer import recommend_charging_plan
from classifier import TicketClassifier
from config import Config
from database import (
    claim_jira_issue_sync,
    get_ticket_details,
    mark_jira_issue_sync_failed,
    save_diagnostics,
    save_jira_issue,
    save_resolution,
    update_ticket_analysis,
)
from diagnostics import run_multi_source_diagnostics
from integrations.jira_services import JiraClient, JiraIntegrationError
from resolution import generate_structured_resolution
from retrieval import KnowledgeBaseRetriever
from severity import assign_priority


def _clamp01(value: float) -> float:
    """Normalize a numeric score into [0.0, 1.0]."""
    return round(max(0.0, min(1.0, float(value))), 4)


class DiagnosisAgent:
    """Analyzes ticket context, ML classification, and multi-source diagnostics."""

    name = "DiagnosisAgent"

    def run(
        self,
        ticket_data: Dict[str, Any],
        classification: Dict[str, Any],
        diagnostic_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        evidence_sufficient = bool(diagnostic_result.get("evidence_sufficient"))
        sources_found = int(diagnostic_result.get("sources_found", 0))
        payment_mismatch = bool(diagnostic_result.get("payment_energy_mismatch"))
        ocpp_status = diagnostic_result.get("ocpp_status", "Unknown")
        ocpp_error = diagnostic_result.get("ocpp_error_code", "Unknown")
        session_status = diagnostic_result.get("session_status", "Unknown")
        energy_kwh = diagnostic_result.get("energy_delivered_kwh")
        payment_status = diagnostic_result.get("payment_status", "Unverified")
        payment_amount = diagnostic_result.get("payment_amount_inr")
        clf_conf = float(classification.get("confidence", 0.5))

        if not evidence_sufficient:
            root_cause = "Insufficient diagnostic evidence"
            explanation = (
                f"Only {sources_found}/3 simulated diagnostic sources returned records "
                f"(OCPP found: {diagnostic_result.get('ocpp_found')}, "
                f"Session found: {diagnostic_result.get('session_found')}, "
                f"Payment found: {diagnostic_result.get('payment_found')}). "
                "Root cause cannot be determined without fabricating telemetry."
            )
            diag_conf = _clamp01(0.20 + (0.10 * sources_found))
        elif payment_mismatch and ocpp_status.lower() == "faulted":
            root_cause = (
                f"Payment captured (INR {payment_amount}) but charger faulted "
                f"({ocpp_error}) with {energy_kwh} kWh delivered"
            )
            explanation = (
                "Cross-check of simulated OCPP 1.6 logs, session telemetry, and payment records "
                f"confirms a critical payment-vs-energy mismatch: payment is {payment_status}, "
                f"session is {session_status} ({energy_kwh} kWh), and charger is {ocpp_status} ({ocpp_error})."
            )
            diag_conf = _clamp01(0.85 + 0.10 * clf_conf)
        elif payment_mismatch:
            root_cause = f"Payment-versus-energy mismatch ({ocpp_error})"
            explanation = (
                f"Simulated telemetry shows payment {payment_status} (INR {payment_amount}) "
                f"while session status is {session_status} with {energy_kwh} kWh delivered."
            )
            diag_conf = _clamp01(0.82 + 0.10 * clf_conf)
        elif ocpp_status.lower() in ("faulted", "unavailable"):
            root_cause = f"EVSE {ocpp_status} ({ocpp_error})"
            explanation = (
                f"Simulated OCPP 1.6 logs report charger status '{ocpp_status}' with error '{ocpp_error}'. "
                f"Session status: {session_status}."
            )
            diag_conf = _clamp01(0.80 + 0.10 * clf_conf)
        elif ocpp_error == "HighTemperature":
            root_cause = "Charger thermal derating (HighTemperature)"
            explanation = (
                "Simulated OCPP 1.6 telemetry indicates power throttling due to cabinet HighTemperature."
            )
            diag_conf = _clamp01(0.78 + 0.10 * clf_conf)
        else:
            root_cause = f"{classification.get('category')} inquiry with healthy station telemetry"
            explanation = (
                f"Simulated OCPP status is {ocpp_status}, session is {session_status} "
                f"({energy_kwh} kWh), and payment is {payment_status}."
            )
            diag_conf = _clamp01(0.70 + 0.15 * clf_conf)

        return {
            "agent": self.name,
            "root_cause": root_cause,
            "diagnosis_explanation": explanation,
            "diagnosis_confidence": diag_conf,
        }


class RetrievalAgent:
    """Searches the EV Knowledge Base for relevant SOPs using TF-IDF cosine similarity."""

    name = "RetrievalAgent"

    def __init__(self, retriever: Optional[KnowledgeBaseRetriever] = None) -> None:
        self.retriever = retriever or KnowledgeBaseRetriever()

    def run(
        self,
        issue_description: str,
        category: str,
        diagnostic_result: Dict[str, Any],
        diagnosis: Dict[str, Any],
    ) -> Dict[str, Any]:
        query_parts = [
            issue_description,
            category,
            diagnostic_result.get("ocpp_error_code", ""),
            diagnosis.get("root_cause", ""),
        ]
        if diagnostic_result.get("payment_energy_mismatch"):
            query_parts.append("payment captured 0 kwh refund mismatch")
        if not diagnostic_result.get("evidence_sufficient"):
            query_parts.append("escalation verification")

        query = " ".join(p for p in query_parts if p).strip()
        articles = self.retriever.retrieve(query, top_k=3)
        top_sim = _clamp01(articles[0]["similarity"]) if articles else 0.0

        return {
            "agent": self.name,
            "query": query,
            "articles": articles,
            "retrieval_similarity": top_sim,
        }


class ResolutionAgent:
    """Generates structured resolution steps and driver-facing instructions."""

    name = "ResolutionAgent"

    def run(
        self,
        category: str,
        priority: str,
        diagnosis: Dict[str, Any],
        diagnostic_result: Dict[str, Any],
        retrieval: Dict[str, Any],
    ) -> Dict[str, Any]:
        res = generate_structured_resolution(
            category=category,
            priority=priority,
            root_cause=diagnosis["root_cause"],
            diagnostic_result=diagnostic_result,
            retrieved_articles=retrieval["articles"],
        )
        return {
            "agent": self.name,
            **res,
        }


class ValidationAgent:
    """
    Validates diagnosis, retrieval, and resolution completeness using the heuristic formula:
    Combined Confidence = (0.40 * Diagnosis Confidence)
                        + (0.40 * Retrieval Similarity)
                        + (0.20 * Resolution Completeness)
    """

    name = "ValidationAgent"

    def run(
        self,
        diagnosis_confidence: float,
        retrieval_similarity: float,
        resolution_completeness: float,
    ) -> Dict[str, Any]:
        d_conf = _clamp01(diagnosis_confidence)
        r_sim = _clamp01(retrieval_similarity)
        r_comp = _clamp01(resolution_completeness)

        combined = _clamp01((0.40 * d_conf) + (0.40 * r_sim) + (0.20 * r_comp))

        explanation = (
            f"Heuristic Combined Confidence = 0.40 * {d_conf:.2f} (Diagnosis) "
            f"+ 0.40 * {r_sim:.2f} (Retrieval) + 0.20 * {r_comp:.2f} (Completeness) = {combined:.2f}. "
            "Note: This score is a weighted heuristic for triage gating, not a statistically calibrated probability."
        )

        return {
            "agent": self.name,
            "diagnosis_confidence": d_conf,
            "retrieval_similarity": r_sim,
            "resolution_completeness": r_comp,
            "combined_confidence": combined,
            "validation_explanation": explanation,
        }


class EscalationAgent:
    """Determines whether a ticket must be escalated to a human EV operator."""

    name = "EscalationAgent"

    def __init__(self, threshold: Optional[float] = None) -> None:
        self.threshold = (
            threshold if threshold is not None else Config.ESCALATION_CONFIDENCE_THRESHOLD
        )

    def run(
        self,
        diagnostic_result: Dict[str, Any],
        validation: Dict[str, Any],
        priority: str,
        issue_description: str,
        classification: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        reasons: List[str] = []
        evidence_sufficient = bool(diagnostic_result.get("evidence_sufficient"))
        combined_conf = float(validation.get("combined_confidence", 0.0))
        ocpp_error = (diagnostic_result.get("ocpp_error_code") or "").lower()
        text_lower = (issue_description or "").lower()

        if not evidence_sufficient:
            reasons.append(
                f"Insufficient diagnostic evidence ({diagnostic_result.get('sources_found', 0)}/3 sources verified)."
            )

        if combined_conf < self.threshold:
            reasons.append(
                f"Combined confidence ({combined_conf:.2f}) is below threshold ({self.threshold:.2f})."
            )

        if classification and classification.get("human_review_required"):
            r_reason = classification.get("routing_reason") or (
                "Low or ambiguous ML classification confidence; human review required."
            )
            reasons.append(r_reason)

        if ocpp_error == "groundfailure" or any(
            kw in text_lower for kw in ("sparks", "smoke", "burning", "shock")
        ):
            reasons.append("Potential electrical/hardware safety hazard detected.")

        escalated = len(reasons) > 0
        escalation_reason = " ".join(reasons) if escalated else ""

        return {
            "agent": self.name,
            "escalated": escalated,
            "escalation_reason": escalation_reason,
            "operator_summary": (
                f"Escalated to human operator: {escalation_reason}"
                if escalated
                else "Confidence and diagnostic evidence meet automated triage criteria."
            ),
        }


class OptimizationAgent:
    """
    Advisory charging optimization agent that consumes ticket diagnostics and
    historical ACN-Data analytics to suggest alternative stations/time windows.
    Never executes charger resets, refunds, or physical/financial actions.
    """

    name = "OptimizationAgent"

    def __init__(self, db_path: Optional[str] = None, model_path: Optional[str] = None) -> None:
        self.db_path = db_path
        self.model_path = model_path

    def run(
        self,
        ticket_data: Dict[str, Any],
        diagnostic_result: Dict[str, Any],
        classification: Dict[str, Any],
        connection_hour: int = 9,
        day_of_week: int = 1,
        month: int = 1,
        tariff_per_kwh: Optional[float] = None,
    ) -> Dict[str, Any]:
        plan = recommend_charging_plan(
            connection_hour=connection_hour,
            day_of_week=day_of_week,
            month=month,
            station_id=ticket_data.get("charger_id"),
            tariff_per_kwh=tariff_per_kwh,
            top_k=3,
            db_path=self.db_path,
            model_path=self.model_path,
        )
        primary = plan["primary_recommendation"]
        ocpp_status = (diagnostic_result.get("ocpp_status") or "Unknown").lower()
        category = classification.get("category", "General EV Support")
        advisory_reason = (
            f"Advisory only (no physical/financial execution): for {category} "
            f"(OCPP status: {ocpp_status}), top historical alternative is "
            f"{primary['station_id']} during {primary['recommended_time_window']} "
            f"(score {primary['score']}/100, congestion {primary['expected_congestion_level']})."
        )
        return {
            "agent": self.name,
            "advisory_only": True,
            "auto_executed": False,
            "requires_human_approval": True,
            "advisory_summary": advisory_reason,
            "plan": plan,
        }


class ChargePilotOrchestrator:
    """
    Coordinates the complete EV ticket resolution workflow:
    Submission -> Classification -> Diagnostics -> Priority -> Retrieval
    -> Resolution -> Validation -> Escalation -> Action Engine -> Audit Logging.
    """

    def __init__(
        self,
        classifier: Optional[TicketClassifier] = None,
        retriever: Optional[KnowledgeBaseRetriever] = None,
        db_path: Optional[str] = None,
        ocpp_path: Optional[str] = None,
        sessions_path: Optional[str] = None,
        payments_path: Optional[str] = None,
        jira_client: Optional[JiraClient] = None,
        jira_enabled: Optional[bool] = None,
    ) -> None:
        self.db_path = db_path
        self.ocpp_path = ocpp_path
        self.sessions_path = sessions_path
        self.payments_path = payments_path
        self.jira_client = jira_client or JiraClient.from_config()
        self.jira_enabled = (
            Config.JIRA_ENABLED if jira_enabled is None else bool(jira_enabled)
        )

        self.classifier = classifier or TicketClassifier()
        self.retriever = retriever or KnowledgeBaseRetriever()

        self.diagnosis_agent = DiagnosisAgent()
        self.retrieval_agent = RetrievalAgent(self.retriever)
        self.resolution_agent = ResolutionAgent()
        self.validation_agent = ValidationAgent()
        self.escalation_agent = EscalationAgent()
        self.optimization_agent = OptimizationAgent(db_path=self.db_path)

    def process_ticket(self, ticket_id: str) -> Dict[str, Any]:
        """Execute all pipeline stages and five agents for an existing ticket_id."""
        ticket = get_ticket_details(ticket_id, db_path=self.db_path)
        if not ticket:
            raise ValueError(f"Ticket '{ticket_id}' not found in database.")
        if ticket.get("diagnostic") is not None and ticket.get("resolution") is not None:
            self._sync_jira_issue(ticket)
            return get_ticket_details(ticket_id, db_path=self.db_path)

        started = time.perf_counter()
        agent_trace: List[Dict[str, Any]] = []

        # Step 1: Audit ticket ingestion
        log_audit_event(
            ticket_id=ticket_id,
            event_type="TICKET_SUBMITTED",
            actor=ticket["driver_name"],
            details=f"Ticket submitted for charger {ticket['charger_id']} (Session {ticket['session_id']}).",
            db_path=self.db_path,
        )

        # Step 2: NLP Classification
        classification = self.classifier.predict(ticket["issue_description"])
        log_audit_event(
            ticket_id=ticket_id,
            event_type="TICKET_CLASSIFIED",
            actor="TicketClassifier",
            details=(
                f"Classified as '{classification['category']}' "
                f"(heuristic confidence: {classification['confidence']:.2f}, "
                f"band: {classification.get('confidence_band', 'Unknown')}, "
                f"human_review: {classification.get('human_review_required', False)})."
            ),
            metadata=classification,
            db_path=self.db_path,
        )

        # Step 3: Multi-source Diagnostics (Simulated)
        diagnostic_result = run_multi_source_diagnostics(
            charger_id=ticket["charger_id"],
            session_id=ticket["session_id"],
            payment_tx_id=ticket["payment_tx_id"],
            ocpp_path=self.ocpp_path,
            sessions_path=self.sessions_path,
            payments_path=self.payments_path,
        )
        save_diagnostics(ticket_id, diagnostic_result, db_path=self.db_path)
        log_audit_event(
            ticket_id=ticket_id,
            event_type="DIAGNOSTICS_COMPLETED",
            actor="DiagnosticEngine",
            details=diagnostic_result["findings_summary"],
            metadata={"sources_found": diagnostic_result["sources_found"]},
            db_path=self.db_path,
        )

        # Step 4: Priority Assignment
        priority_info = assign_priority(
            issue_description=ticket["issue_description"],
            category=classification["category"],
            diagnostic_result=diagnostic_result,
            classification_confidence=classification["confidence"],
        )
        log_audit_event(
            ticket_id=ticket_id,
            event_type="PRIORITY_ASSIGNED",
            actor="SeverityEngine",
            details=f"Assigned {priority_info['priority']} ({priority_info['priority_label']}): {priority_info['reason']}",
            metadata=priority_info,
            db_path=self.db_path,
        )

        # Step 5: Agent 1 - DiagnosisAgent
        diagnosis = self.diagnosis_agent.run(ticket, classification, diagnostic_result)
        agent_trace.append(
            {
                "step": 1,
                "agent": diagnosis["agent"],
                "summary": diagnosis["root_cause"],
                "confidence": diagnosis["diagnosis_confidence"],
            }
        )

        # Step 6: Agent 2 - RetrievalAgent
        retrieval = self.retrieval_agent.run(
            issue_description=ticket["issue_description"],
            category=classification["category"],
            diagnostic_result=diagnostic_result,
            diagnosis=diagnosis,
        )
        agent_trace.append(
            {
                "step": 2,
                "agent": retrieval["agent"],
                "summary": f"Retrieved {len(retrieval['articles'])} EV SOP articles",
                "similarity": retrieval["retrieval_similarity"],
            }
        )

        # Step 7: Agent 3 - ResolutionAgent
        resolution = self.resolution_agent.run(
            category=classification["category"],
            priority=priority_info["priority"],
            diagnosis=diagnosis,
            diagnostic_result=diagnostic_result,
            retrieval=retrieval,
        )
        agent_trace.append(
            {
                "step": 3,
                "agent": resolution["agent"],
                "summary": f"Generated {len(resolution['recommended_steps'])} resolution steps",
                "completeness": resolution["resolution_completeness"],
            }
        )

        # Step 8: Agent 4 - ValidationAgent
        validation = self.validation_agent.run(
            diagnosis_confidence=diagnosis["diagnosis_confidence"],
            retrieval_similarity=retrieval["retrieval_similarity"],
            resolution_completeness=resolution["resolution_completeness"],
        )
        agent_trace.append(
            {
                "step": 4,
                "agent": validation["agent"],
                "summary": validation["validation_explanation"],
                "combined_confidence": validation["combined_confidence"],
            }
        )

        # Step 9: Agent 5 - EscalationAgent
        escalation = self.escalation_agent.run(
            diagnostic_result=diagnostic_result,
            validation=validation,
            priority=priority_info["priority"],
            issue_description=ticket["issue_description"],
            classification=classification,
        )
        agent_trace.append(
            {
                "step": 5,
                "agent": escalation["agent"],
                "summary": escalation["operator_summary"],
                "escalated": escalation["escalated"],
            }
        )

        # Persist resolution & agent trace
        save_resolution(
            ticket_id=ticket_id,
            root_cause=diagnosis["root_cause"],
            diagnosis_explanation=diagnosis["diagnosis_explanation"],
            retrieved_articles=retrieval["articles"],
            recommended_steps=resolution["recommended_steps"],
            driver_instructions=resolution["driver_instructions"],
            validation_explanation=validation["validation_explanation"],
            agent_trace=agent_trace,
            db_path=self.db_path,
        )

        # Step 10: Action Engine
        actions = determine_and_record_actions(
            ticket_id=ticket_id,
            category=classification["category"],
            diagnostic_result=diagnostic_result,
            escalated=escalation["escalated"],
            escalation_reason=escalation["escalation_reason"],
            db_path=self.db_path,
        )

        # Advisory Charging Optimization (read-only recommendation; never executes physical/financial actions)
        opt_advisory = self.optimization_agent.run(
            ticket_data=ticket,
            diagnostic_result=diagnostic_result,
            classification=classification,
        )
        log_audit_event(
            ticket_id=ticket_id,
            event_type="OPTIMIZATION_RECOMMENDED",
            actor=self.optimization_agent.name,
            details=opt_advisory["advisory_summary"],
            metadata={
                "advisory_only": True,
                "auto_executed": False,
                "data_basis": opt_advisory["plan"]["data_basis"],
                "live_availability_verified": False,
                "primary_station": opt_advisory["plan"]["primary_recommendation"]["station_id"],
                "recommended_time_window": opt_advisory["plan"]["primary_recommendation"]["recommended_time_window"],
                "score": opt_advisory["plan"]["primary_recommendation"]["score"],
                "recommendation_confidence": opt_advisory["plan"]["primary_recommendation"]["recommendation_confidence"],
            },
            db_path=self.db_path,
        )

        has_pending_approval = any(a["requires_approval"] for a in actions)
        # If pending operator approvals already exist and only ML confidence triggered human review
        # (with sufficient diagnostics and combined confidence), preserve 'Pending Approval' status.
        core_escalation = (
            (not diagnostic_result.get("evidence_sufficient"))
            or float(validation.get("combined_confidence", 0.0)) < self.escalation_agent.threshold
            or (diagnostic_result.get("ocpp_error_code") or "").lower() == "groundfailure"
            or any(kw in (ticket["issue_description"] or "").lower() for kw in ("sparks", "smoke", "burning", "shock"))
        )

        if has_pending_approval and not core_escalation:
            final_status = "Pending Approval"
            if classification.get("human_review_required"):
                log_audit_event(
                    ticket_id=ticket_id,
                    event_type="HUMAN_REVIEW_ROUTED",
                    actor="EscalationAgent",
                    details=classification.get("routing_reason") or "Routed for human review alongside pending approvals.",
                    db_path=self.db_path,
                )
        elif escalation["escalated"]:
            final_status = "Escalated"
            log_audit_event(
                ticket_id=ticket_id,
                event_type="TICKET_ESCALATED",
                actor="EscalationAgent",
                details=escalation["escalation_reason"],
                db_path=self.db_path,
            )
        elif has_pending_approval:
            final_status = "Pending Approval"
        else:
            final_status = "In Review"

        is_escalated_flag = bool(escalation["escalated"]) and not (has_pending_approval and not core_escalation)

        update_ticket_analysis(
            ticket_id=ticket_id,
            category=classification["category"],
            classification_confidence=classification["confidence"],
            priority=priority_info["priority"],
            priority_reason=priority_info["reason"],
            status=final_status,
            combined_confidence=validation["combined_confidence"],
            diagnosis_confidence=validation["diagnosis_confidence"],
            retrieval_similarity=validation["retrieval_similarity"],
            resolution_completeness=validation["resolution_completeness"],
            escalated=is_escalated_flag,
            escalation_reason=escalation["escalation_reason"] if is_escalated_flag else "",
            db_path=self.db_path,
        )

        record_triage(self.db_path, ticket_id, (time.perf_counter() - started) * 1000)
        completed_ticket = get_ticket_details(ticket_id, db_path=self.db_path)
        self._sync_jira_issue(completed_ticket)
        return get_ticket_details(ticket_id, db_path=self.db_path)

    def _sync_jira_issue(self, ticket: Optional[Dict[str, Any]]) -> None:
        if (
            not self.jira_enabled
            or not ticket
            or not ticket.get("escalated")
            or ticket.get("jira_issue_id")
            or ticket.get("jira_issue_key")
        ):
            return
        ticket_id = ticket["ticket_id"]
        if not claim_jira_issue_sync(ticket_id, db_path=self.db_path):
            return
        try:
            issue = self.jira_client.find_or_create_issue(ticket)
            saved_issue = save_jira_issue(
                ticket_id=ticket_id,
                issue_id=issue["id"],
                issue_key=issue["key"],
                db_path=self.db_path,
            )
            event_type = (
                "JIRA_ISSUE_REUSED" if issue.get("reused") else "JIRA_ISSUE_CREATED"
            )
            log_audit_event(
                ticket_id=ticket_id,
                event_type=event_type,
                actor="JiraIntegration",
                details=f"Jira issue {saved_issue['key']} linked to this ticket.",
                metadata={
                    "jira_issue_id": saved_issue["id"],
                    "jira_issue_key": saved_issue["key"],
                },
                db_path=self.db_path,
            )
        except JiraIntegrationError as exc:
            mark_jira_issue_sync_failed(ticket_id, db_path=self.db_path)
            log_audit_event(
                ticket_id=ticket_id,
                event_type="JIRA_ISSUE_FAILED",
                actor="JiraIntegration",
                details=str(exc),
                db_path=self.db_path,
            )
