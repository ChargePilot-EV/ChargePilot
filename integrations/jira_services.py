"""Jira Cloud issue creation for ChargePilot human escalations."""

import json
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from config import Config


class JiraIntegrationError(RuntimeError):
    """Raised when Jira cannot be reached or returns an unusable response."""


class JiraClient:
    """Minimal Jira REST client using a scoped Atlassian API token."""

    def __init__(
        self,
        site_url: str,
        project_key: str,
        email: str,
        api_token: str,
        cloud_id: str = "",
        issue_type: str = "Task",
        timeout: float = 10,
        session: Optional[Any] = None,
    ) -> None:
        self.site_url = (site_url or "").strip().rstrip("/")
        self.project_key = (project_key or "").strip()
        self.email = (email or "").strip()
        self.api_token = api_token or ""
        self.cloud_id = (cloud_id or "").strip()
        self.issue_type = (issue_type or "Task").strip()
        self.timeout = timeout
        self.session = session

    @classmethod
    def from_config(cls) -> "JiraClient":
        return cls(
            site_url=Config.JIRA_SITE_URL,
            project_key=Config.JIRA_PROJECT_KEY,
            email=Config.JIRA_EMAIL,
            api_token=Config.JIRA_API_TOKEN,
            cloud_id=Config.JIRA_CLOUD_ID,
            issue_type=Config.JIRA_ISSUE_TYPE,
            timeout=Config.JIRA_TIMEOUT_SECONDS,
        )

    def _request_json(
        self, method: str, path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        if not self.email or not self.api_token:
            raise JiraIntegrationError(
                "Jira is enabled but JIRA_EMAIL or JIRA_API_TOKEN is not configured."
            )
        if not self.site_url or not self.project_key:
            raise JiraIntegrationError(
                "Jira is enabled but the Jira site or project key is not configured."
            )

        url = f"{self._api_base()}{path}"
        request = (
            getattr(self.session, method.lower())
            if self.session is not None
            else getattr(requests, method.lower())
        )
        try:
            response = request(
                url,
                auth=(self.email, self.api_token),
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                timeout=self.timeout,
                **kwargs,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.HTTPError as exc:
            response = exc.response
            status = response.status_code if response is not None else "unknown"
            detail = ""
            if response is not None:
                try:
                    error_payload = response.json()
                except ValueError:
                    error_payload = None
                if isinstance(error_payload, dict):
                    messages = error_payload.get("errorMessages") or []
                    field_errors = error_payload.get("errors") or {}
                    detail_value = {
                        "errorMessages": messages,
                        "errors": field_errors,
                    }
                    detail = json.dumps(detail_value, ensure_ascii=True)[:500]
                elif response.text:
                    detail = response.text.strip()[:500]
            detail_message = f" Jira response: {detail}" if detail else ""
            raise JiraIntegrationError(
                f"Jira API returned HTTP {status} for {path}.{detail_message}"
            ) from None
        except requests.RequestException:
            raise JiraIntegrationError(
                f"Jira API request failed for {path}."
            ) from None
        except (TypeError, ValueError):
            raise JiraIntegrationError(
                f"Jira API returned invalid JSON for {path}."
            ) from None

        if not isinstance(payload, dict):
            raise JiraIntegrationError(
                f"Jira API returned an unexpected response for {path}."
            )
        return payload

    def _api_base(self) -> str:
        if not self.cloud_id:
            request = (
                self.session.get
                if self.session is not None
                else requests.get
            )
            try:
                response = request(
                    f"{self.site_url}/_edge/tenant_info",
                    headers={"Accept": "application/json"},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                tenant = response.json()
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                raise JiraIntegrationError(
                    f"Jira tenant lookup returned HTTP {status}."
                ) from None
            except requests.RequestException:
                raise JiraIntegrationError("Jira tenant lookup failed.") from None
            except (TypeError, ValueError):
                raise JiraIntegrationError(
                    "Jira tenant lookup returned invalid JSON."
                ) from None

            if not isinstance(tenant, dict) or not tenant.get("cloudId"):
                raise JiraIntegrationError(
                    "Jira tenant lookup did not provide a cloud ID; set JIRA_CLOUD_ID."
                )
            self.cloud_id = str(tenant["cloudId"]).strip()

        return (
            "https://api.atlassian.com/ex/jira/"
            f"{quote(self.cloud_id, safe='')}/rest/api/3"
        )

    @staticmethod
    def _ticket_marker(ticket_id: str) -> str:
        return "cp-ticket-" + re.sub(r"[^A-Za-z0-9_-]", "-", ticket_id)

    @staticmethod
    def _adf_description(ticket: Dict[str, Any]) -> Dict[str, Any]:
        diagnostic = ticket.get("diagnostic") or {}
        resolution = ticket.get("resolution") or {}
        steps = resolution.get("recommended_steps") or []
        articles = resolution.get("retrieved_articles") or []
        sections = [
            ("ChargePilot ticket", ticket.get("ticket_id")),
            ("Driver", ticket.get("driver_name")),
            ("Issue report", ticket.get("issue_description")),
            (
                "Ticket references",
                "Charger: {charger}; Session: {session}; Payment: {payment}".format(
                    charger=ticket.get("charger_id") or "N/A",
                    session=ticket.get("session_id") or "N/A",
                    payment=ticket.get("payment_tx_id") or "N/A",
                ),
            ),
            (
                "Triage",
                "Category: {category}; Priority: {priority}; Confidence: {confidence}".format(
                    category=ticket.get("category") or "Unclassified",
                    priority=ticket.get("priority") or "Unassigned",
                    confidence=ticket.get("combined_confidence")
                    if ticket.get("combined_confidence") is not None
                    else "N/A",
                ),
            ),
            ("AI diagnosis", resolution.get("root_cause")),
            ("Diagnosis details", resolution.get("diagnosis_explanation")),
            ("Validation", resolution.get("validation_explanation")),
            (
                "Diagnostic and troubleshooting findings",
                diagnostic.get("findings_summary"),
            ),
            (
                "Telemetry",
                "OCPP: {ocpp} ({error}); Session: {session}; Payment: {payment}; "
                "Energy delivered: {energy} kWh".format(
                    ocpp=diagnostic.get("ocpp_status") or "N/A",
                    error=diagnostic.get("ocpp_error_code") or "N/A",
                    session=diagnostic.get("session_status") or "N/A",
                    payment=diagnostic.get("payment_status") or "N/A",
                    energy=diagnostic.get("energy_delivered_kwh")
                    if diagnostic.get("energy_delivered_kwh") is not None
                    else "N/A",
                ),
            ),
            ("Recommended troubleshooting steps", "\n".join(str(s) for s in steps) or "N/A"),
            ("Driver instructions", resolution.get("driver_instructions")),
            (
                "Relevant EV knowledge articles",
                "\n".join(
                    str(article.get("title") or article.get("id") or "")
                    for article in articles
                )
                or "N/A",
            ),
            ("Escalation reason", ticket.get("escalation_reason")),
        ]

        content: List[Dict[str, Any]] = []
        for heading, value in sections:
            content.append(
                {
                    "type": "heading",
                    "attrs": {"level": 3},
                    "content": [{"type": "text", "text": heading}],
                }
            )
            content.append(
                {
                    "type": "paragraph",
                    "content": [
                        {
                            "type": "text",
                            "text": str(value).strip() if value else "N/A",
                        }
                    ],
                }
            )
        return {"type": "doc", "version": 1, "content": content}

    def find_or_create_issue(self, ticket: Dict[str, Any]) -> Dict[str, Any]:
        ticket_id = str(ticket.get("ticket_id") or "").strip()
        if not ticket_id:
            raise JiraIntegrationError("Cannot create a Jira issue without a ticket ID.")

        marker = self._ticket_marker(ticket_id)
        project_key = self.project_key.replace("\\", "\\\\").replace('"', '\\"')
        jql = (
            f'project = "{project_key}" AND labels = "{marker}" '
            "ORDER BY created ASC"
        )
        search_result = self._request_json(
            "get",
            "/search/jql",
            params={"jql": jql, "maxResults": 1, "fields": ["id", "key"]},
        )
        existing = search_result.get("issues") or []
        if existing:
            issue = existing[0]
            if issue.get("id") and issue.get("key"):
                return {
                    "id": str(issue["id"]),
                    "key": str(issue["key"]),
                    "reused": True,
                }
            raise JiraIntegrationError(
                "Jira duplicate search returned an issue without an ID or key."
            )

        description = str(ticket.get("issue_description") or "Human escalation")
        summary_text = " ".join(description.split())
        summary = f"[{ticket_id}] {summary_text}".strip()[:255]
        result = self._request_json(
            "post",
            "/issue",
            json={
                "fields": {
                    "project": {"key": self.project_key},
                    "summary": summary,
                    "issuetype": {"name": self.issue_type},
                    "labels": ["chargepilot", marker],
                    "description": self._adf_description(ticket),
                }
            },
        )
        if not result.get("id") or not result.get("key"):
            raise JiraIntegrationError(
                "Jira issue creation response did not include an ID and key."
            )
        return {
            "id": str(result["id"]),
            "key": str(result["key"]),
            "reused": False,
        }
