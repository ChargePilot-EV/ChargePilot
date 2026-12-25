import json

import requests

from agents import ChargePilotOrchestrator
from app import create_app
from database import (
    claim_jira_issue_sync,
    create_ticket,
    get_ticket_details,
    init_db,
    save_jira_issue,
)
from integrations.jira_services import JiraClient, JiraIntegrationError


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            response._content = json.dumps(self.payload).encode("utf-8")
            raise requests.HTTPError(response=response)

    def json(self):
        return self.payload


class FakeJiraSession:
    def __init__(self, search_payload, create_payload=None, search_status_code=200):
        self.search_payload = search_payload
        self.create_payload = create_payload
        self.search_status_code = search_status_code
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(("get", url, kwargs))
        if url.endswith("/search/jql"):
            return FakeResponse(self.search_payload, self.search_status_code)
        return FakeResponse({"cloudId": "cloud-123"})

    def post(self, url, **kwargs):
        self.calls.append(("post", url, kwargs))
        if url.endswith("/search/jql"):
            return FakeResponse(self.search_payload)
        return FakeResponse(self.create_payload)


def _ticket():
    return {
        "ticket_id": "CP-20261224-ABC123",
        "driver_name": "Test Driver",
        "issue_description": "Charger stopped during a session.",
        "charger_id": "CHG-101",
        "session_id": "SES-101",
        "payment_tx_id": "TX-101",
        "category": "Charging Session Failure",
        "priority": "P1",
        "combined_confidence": 0.31,
        "escalation_reason": "Insufficient diagnostic evidence.",
        "diagnostic": {
            "findings_summary": "No charger or payment records were found.",
            "ocpp_status": "Unknown",
            "ocpp_error_code": "Unknown",
            "session_status": "Unknown",
            "payment_status": "Unverified",
            "energy_delivered_kwh": None,
        },
        "resolution": {
            "root_cause": "Insufficient diagnostic evidence",
            "diagnosis_explanation": "No telemetry was available.",
            "recommended_steps": ["Verify the station and session records."],
            "retrieved_articles": [{"title": "Station troubleshooting"}],
        },
    }


def _client(session):
    return JiraClient(
        site_url="https://snehapriyachavan.atlassian.net",
        project_key="CHAR",
        email="jira-bot@example.com",
        api_token="test-token",
        session=session,
    )


def _all_adf_text(value):
    if isinstance(value, dict):
        text = value.get("text", "")
        return text + "".join(_all_adf_text(child) for child in value.values())
    if isinstance(value, list):
        return "".join(_all_adf_text(child) for child in value)
    return ""


def test_jira_client_creates_issue_with_ticket_context_and_marker():
    session = FakeJiraSession(
        {"issues": []},
        {"id": "9001", "key": "CHAR-17"},
    )

    issue = _client(session).find_or_create_issue(_ticket())

    assert issue == {"id": "9001", "key": "CHAR-17", "reused": False}
    calls = [call for call in session.calls if call[1].endswith("/search/jql")]
    assert len(calls) == 1
    method, search_url, search_kwargs = calls[0]
    assert method == "get"
    assert search_url.endswith("/rest/api/3/search/jql")
    assert 'project = "CHAR"' in search_kwargs["params"]["jql"]
    assert "labels = \"cp-ticket-CP-20261224-ABC123\"" in search_kwargs["params"]["jql"]
    assert search_kwargs["params"]["fields"] == ["id", "key"]
    create_calls = [call for call in session.calls if call[1].endswith("/issue")]
    assert len(create_calls) == 1
    _, create_url, create_kwargs = create_calls[0]
    assert create_url.endswith("/rest/api/3/issue")
    assert create_kwargs["auth"] == ("jira-bot@example.com", "test-token")
    fields = create_kwargs["json"]["fields"]
    assert fields["project"] == {"key": "CHAR"}
    assert fields["labels"] == ["chargepilot", "cp-ticket-CP-20261224-ABC123"]
    description = _all_adf_text(fields["description"])
    assert "Insufficient diagnostic evidence." in description
    assert "No charger or payment records were found." in description
    assert "Verify the station and session records." in description


def test_jira_client_reuses_existing_ticket_issue_without_creating_another():
    session = FakeJiraSession({"issues": [{"id": "9001", "key": "CHAR-17"}]})

    issue = _client(session).find_or_create_issue(_ticket())

    assert issue == {"id": "9001", "key": "CHAR-17", "reused": True}
    assert not any(call[1].endswith("/issue") for call in session.calls)


def test_jira_http_errors_include_api_response_details():
    session = FakeJiraSession(
        {"errorMessages": ["The JQL query is invalid."], "errors": {}},
        search_status_code=400,
    )

    try:
        _client(session).find_or_create_issue(_ticket())
    except JiraIntegrationError as exc:
        assert "HTTP 400" in str(exc)
        assert "The JQL query is invalid." in str(exc)
    else:
        raise AssertionError("Expected Jira search failure.")


def test_non_escalated_ticket_skips_jira(tmp_path):
    db_path = str(tmp_path / "jira-no-escalation.db")
    init_db(db_path=db_path)
    ticket_id = create_ticket(
        driver_name="Test Driver",
        email="driver@example.com",
        charger_id="CHG-101",
        session_id="SES-101",
        payment_tx_id="TX-101",
        issue_description="Charging information request.",
        db_path=db_path,
    )

    class UnexpectedJiraClient:
        def find_or_create_issue(self, ticket):
            raise AssertionError("Jira must not be called for a non-escalated ticket.")

    orchestrator = ChargePilotOrchestrator(
        db_path=db_path,
        jira_client=UnexpectedJiraClient(),
        jira_enabled=True,
    )

    orchestrator._sync_jira_issue(get_ticket_details(ticket_id, db_path=db_path))

    assert get_ticket_details(ticket_id, db_path=db_path)["jira_issue_key"] is None


def test_escalated_ticket_persists_jira_reference_and_does_not_duplicate(tmp_path):
    db_path = str(tmp_path / "jira-success.db")
    init_db(db_path=db_path)
    ticket_id = create_ticket(
        driver_name="Test Driver",
        email="driver@example.com",
        charger_id="CHG-UNKNOWN",
        session_id="SES-UNKNOWN",
        payment_tx_id="TX-UNKNOWN",
        issue_description="Charging failed and diagnostic records are unavailable.",
        db_path=db_path,
    )

    class SuccessfulJiraClient:
        calls = 0

        def find_or_create_issue(self, ticket):
            self.calls += 1
            assert ticket["diagnostic"] is not None
            assert ticket["resolution"] is not None
            return {"id": "9001", "key": "CHAR-17", "reused": False}

    jira_client = SuccessfulJiraClient()
    orchestrator = ChargePilotOrchestrator(
        db_path=db_path,
        jira_client=jira_client,
        jira_enabled=True,
    )

    first = orchestrator.process_ticket(ticket_id)
    second = orchestrator.process_ticket(ticket_id)

    assert first["escalated"] == 1
    assert first["jira_issue_id"] == "9001"
    assert first["jira_issue_key"] == "CHAR-17"
    assert first["jira_sync_status"] == "created"
    assert second["jira_issue_key"] == "CHAR-17"
    assert jira_client.calls == 1


def test_jira_failures_are_logged_and_ticket_processing_continues(tmp_path):
    db_path = str(tmp_path / "jira.db")
    init_db(db_path=db_path)
    ticket_id = create_ticket(
        driver_name="Test Driver",
        email="driver@example.com",
        charger_id="CHG-UNKNOWN",
        session_id="SES-UNKNOWN",
        payment_tx_id="TX-UNKNOWN",
        issue_description="Charging failed and diagnostic records are unavailable.",
        db_path=db_path,
    )

    class FailedJiraClient:
        def find_or_create_issue(self, ticket):
            raise JiraIntegrationError("Jira API returned HTTP 503 for /issue.")

    orchestrator = ChargePilotOrchestrator(
        db_path=db_path,
        jira_client=FailedJiraClient(),
        jira_enabled=True,
    )

    result = orchestrator.process_ticket(ticket_id)

    assert result["escalated"] == 1
    assert result["jira_issue_key"] is None
    assert result["jira_sync_status"] == "failed"
    assert any(log["event_type"] == "JIRA_ISSUE_FAILED" for log in result["audit_logs"])
    retried_result = orchestrator.process_ticket(ticket_id)
    assert retried_result["jira_sync_status"] == "failed"
    assert "Jira API returned HTTP 503" in retried_result["audit_logs"][-1]["details"]

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": str(tmp_path / "ticket-classifier.joblib"),
            "JIRA_ENABLED": True,
            "JIRA_EMAIL": "",
            "JIRA_API_TOKEN": "",
        }
    )
    client = app.test_client()
    detail = client.get(f"/tickets/{ticket_id}")
    assert detail.status_code == 200
    assert b"Jira issue creation failed." in detail.data
    assert b"Jira response: Jira API returned HTTP 503 for /issue." in detail.data
    assert b"Retry Jira sync" in detail.data

    retry = client.post(f"/tickets/{ticket_id}/jira-sync", follow_redirects=True)
    assert retry.status_code == 200
    assert b"Jira sync failed:" in retry.data
    assert b"JIRA_EMAIL or JIRA_API_TOKEN is not configured." in retry.data

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert b"Sync failed" in dashboard.data


def test_jira_reference_is_stored_once_and_shown_in_ticket_and_dashboard(tmp_path):
    db_path = str(tmp_path / "jira-display.db")
    model_path = str(tmp_path / "ticket-classifier.joblib")
    init_db(db_path=db_path)
    ticket_id = create_ticket(
        driver_name="Test Driver",
        email="driver@example.com",
        charger_id="CHG-101",
        session_id="SES-101",
        payment_tx_id="TX-101",
        issue_description="Charging stopped unexpectedly.",
        db_path=db_path,
    )

    assert claim_jira_issue_sync(ticket_id, db_path=db_path)
    assert not claim_jira_issue_sync(ticket_id, db_path=db_path)
    saved = save_jira_issue(ticket_id, "9001", "CHAR-17", db_path=db_path)
    assert saved == {"id": "9001", "key": "CHAR-17"}
    assert get_ticket_details(ticket_id, db_path=db_path)["jira_issue_key"] == "CHAR-17"

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": model_path,
        }
    )
    client = app.test_client()

    detail = client.get(f"/tickets/{ticket_id}")
    dashboard = client.get("/dashboard")

    assert detail.status_code == 200
    assert b"CHAR-17" in detail.data
    assert b"https://snehapriyachavan.atlassian.net/browse/CHAR-17" in detail.data
    assert dashboard.status_code == 200
    assert b"CHAR-17" in dashboard.data
