"""Regression tests for Phase C.2: BUG 1 (cross-source IDs), BUG 2 (order independence), BUG 3 (zero similarity), BUG 4 (LIKE escaping)."""

import pytest

from action_engine import process_operator_decision
from agents import ChargePilotOrchestrator, RetrievalAgent
from classifier import TicketClassifier, train_and_save_model
from database import create_ticket, get_ticket_details, init_db, list_tickets
from diagnostics import run_multi_source_diagnostics
from retrieval import KnowledgeBaseRetriever


@pytest.fixture
def c2_env(tmp_path):
    db_path = str(tmp_path / "c2.db")
    clf_path = str(tmp_path / "clf.joblib")
    init_db(db_path=db_path)
    train_and_save_model(model_path=clf_path)
    return {"db_path": db_path, "clf_path": clf_path}


def test_bug1_cross_source_diagnostic_id_validation(c2_env):
    # 1. Fully matching records (Scenario A)
    d_ok = run_multi_source_diagnostics("CHG-BLR-101", "SES-9001", "TXN-5001")
    assert d_ok["evidence_sufficient"] is True
    assert d_ok["cross_source_mismatch"] is False

    # 2. Mismatched charger/session (CHG-BLR-101 vs SES-9005 which belongs to CHG-PUN-505)
    d_cs = run_multi_source_diagnostics("CHG-BLR-101", "SES-9005", "TXN-5005")
    assert d_cs["cross_source_mismatch"] is True
    assert d_cs["evidence_sufficient"] is False
    assert "CROSS_SOURCE_MISMATCH" in d_cs["findings_summary"]

    # 3. Mismatched session/payment (SES-9001 vs TXN-5003 which belongs to SES-9003)
    d_sp = run_multi_source_diagnostics("CHG-BLR-101", "SES-9001", "TXN-5003")
    assert d_sp["cross_source_mismatch"] is True
    assert d_sp["evidence_sufficient"] is False
    assert "TXN-5003" in d_sp["findings_summary"]

    # 4. Multiple simultaneous mismatches (CHG-BLR-101 + SES-9005 + TXN-5003) -> blocks automated refund/reset & escalates
    d_both = run_multi_source_diagnostics("CHG-BLR-101", "SES-9005", "TXN-5003")
    assert len(d_both["cross_source_details"]) == 2
    assert d_both["evidence_sufficient"] is False

    db_path = c2_env["db_path"]
    orch = ChargePilotOrchestrator(
        classifier=TicketClassifier(model_path=c2_env["clf_path"]), db_path=db_path
    )
    tid = create_ticket(
        "Mismatch Driver",
        "mismatch@evdriver.in",
        "CHG-BLR-101",
        "SES-9005",
        "TXN-5003",
        "Paid 500 via UPI but charger faulted with 0 kWh.",
        db_path=db_path,
    )
    det = orch.process_ticket(tid)
    assert det["status"] == "Escalated"
    assert det["escalated"] == 1
    assert not any(a["requires_approval"] == 1 for a in det["actions"])

    # 5. Missing records (0/3)
    d_miss = run_multi_source_diagnostics("CHG-UNKNOWN", "SES-UNKNOWN", "TXN-UNKNOWN")
    assert d_miss["sources_found"] == 0
    assert d_miss["evidence_sufficient"] is False


def test_bug2_action_approval_order_independence(c2_env):
    db_path = c2_env["db_path"]
    orch = ChargePilotOrchestrator(
        classifier=TicketClassifier(model_path=c2_env["clf_path"]), db_path=db_path
    )

    # Sequence A: Approve Refund -> Reject Reset => Resolved
    tid_a = create_ticket(
        "Seq A", "a@ev.in", "CHG-BLR-101", "SES-9001", "TXN-5001",
        "Paid 500 via UPI but charger faulted with 0 kWh.", db_path=db_path
    )
    det_a = orch.process_ticket(tid_a)
    ref_a = [a["id"] for a in det_a["actions"] if a["action_type"] == "RECOMMEND_REFUND"][0]
    rst_a = [a["id"] for a in det_a["actions"] if a["action_type"] == "RECOMMEND_CHARGER_RESET"][0]

    process_operator_decision(ref_a, "Approve", "Lead", "Approved refund", db_path=db_path)
    # One action still pending -> status must remain Pending Approval
    assert get_ticket_details(tid_a, db_path=db_path)["status"] == "Pending Approval"
    process_operator_decision(rst_a, "Reject", "Lead", "No reset needed", db_path=db_path)
    assert get_ticket_details(tid_a, db_path=db_path)["status"] == "Resolved"

    # Sequence B: Reject Reset -> Approve Refund => Resolved (identical!)
    tid_b = create_ticket(
        "Seq B", "b@ev.in", "CHG-BLR-101", "SES-9001", "TXN-5001",
        "Paid 500 via UPI but charger faulted with 0 kWh.", db_path=db_path
    )
    det_b = orch.process_ticket(tid_b)
    ref_b = [a["id"] for a in det_b["actions"] if a["action_type"] == "RECOMMEND_REFUND"][0]
    rst_b = [a["id"] for a in det_b["actions"] if a["action_type"] == "RECOMMEND_CHARGER_RESET"][0]

    process_operator_decision(rst_b, "Reject", "Lead", "No reset needed", db_path=db_path)
    assert get_ticket_details(tid_b, db_path=db_path)["status"] == "Pending Approval"
    process_operator_decision(ref_b, "Approve", "Lead", "Approved refund", db_path=db_path)
    assert get_ticket_details(tid_b, db_path=db_path)["status"] == "Resolved"

    # Repeated approval/rejection must be idempotent (no duplicate audit logs)
    logs_before = len(get_ticket_details(tid_b, db_path=db_path)["audit_logs"])
    process_operator_decision(ref_b, "Approve", "Lead", "Repeat", db_path=db_path)
    process_operator_decision(rst_b, "Reject", "Lead", "Repeat", db_path=db_path)
    assert len(get_ticket_details(tid_b, db_path=db_path)["audit_logs"]) == logs_before

    # Sequence C: All actions rejected => In Review
    tid_c = create_ticket(
        "Seq C", "c@ev.in", "CHG-BLR-101", "SES-9001", "TXN-5001",
        "Paid 500 via UPI but charger faulted with 0 kWh.", db_path=db_path
    )
    det_c = orch.process_ticket(tid_c)
    ref_c = [a["id"] for a in det_c["actions"] if a["action_type"] == "RECOMMEND_REFUND"][0]
    rst_c = [a["id"] for a in det_c["actions"] if a["action_type"] == "RECOMMEND_CHARGER_RESET"][0]
    process_operator_decision(ref_c, "Reject", "Lead", "Reject", db_path=db_path)
    process_operator_decision(rst_c, "Reject", "Lead", "Reject", db_path=db_path)
    assert get_ticket_details(tid_c, db_path=db_path)["status"] == "In Review"


def test_bug3_zero_similarity_knowledge_retrieval():
    ret = KnowledgeBaseRetriever()
    assert ret.retrieve("zzzzqqqqxxxx9999") == []

    agent = RetrievalAgent(ret)
    out = agent.run(
        "zzzzqqqqxxxx9999",
        "",
        {"ocpp_error_code": "", "evidence_sufficient": True},
        {"root_cause": ""},
    )
    assert out["articles"] == []
    assert out["retrieval_similarity"] == 0.0

    # Normal relevant query still retrieves ranked articles
    rel = ret.retrieve("payment captured 500 0 kwh refund", top_k=3)
    assert len(rel) > 0
    assert all(a["similarity"] > 0.0 for a in rel)


def test_bug4_sqlite_like_wildcard_escaping(c2_env):
    db_path = c2_env["db_path"]
    t1 = create_ticket(
        "Normal Driver", "normal@evdriver.in", "CHG-BLR-101", "SES-9001", "TXN-5001",
        "Charger offline at station.", db_path=db_path
    )
    t2 = create_ticket(
        "Special Driver", "spec_ial@evdriver.in", "CHG-MUM-309", "SES-9003", "TXN-5003",
        "Battery at 100% and path C:\\temp failed.", db_path=db_path
    )

    # Literal % matches only t2 (not t1)
    res_pct = list_tickets(search="%", db_path=db_path)
    assert [r["ticket_id"] for r in res_pct] == [t2]

    # Literal _ matches only t2 (not t1)
    res_under = list_tickets(search="_", db_path=db_path)
    assert [r["ticket_id"] for r in res_under] == [t2]

    # Literal backslash matches only t2
    res_bs = list_tickets(search="C:\\temp", db_path=db_path)
    assert [r["ticket_id"] for r in res_bs] == [t2]

    # Partial email & empty search
    assert len(list_tickets(search="normal@ev", db_path=db_path)) == 1
    assert len(list_tickets(search="", db_path=db_path)) == 2
