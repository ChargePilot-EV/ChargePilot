"""Provider interface protocols and simulated default adapters for future CSMS/payment integrations."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, runtime_checkable

from action_engine import process_operator_decision
from diagnostics import (
    fetch_charging_session_telemetry,
    fetch_ocpp_charger_logs,
    fetch_payment_transaction_record,
)


@runtime_checkable
class OCPPConnector(Protocol):
    """Protocol for OCPP 1.6 / 2.0.1 CSMS charger status and fault lookups."""

    def get_charger_status(self, charger_id: str) -> Dict[str, Any]:
        ...


@runtime_checkable
class SessionTelemetryProvider(Protocol):
    """Protocol for charging session meter and kWh telemetry lookups."""

    def get_session_telemetry(self, session_id: str) -> Dict[str, Any]:
        ...


@runtime_checkable
class PaymentGatewayProvider(Protocol):
    """Protocol for payment gateway transaction verification."""

    def get_payment_record(self, payment_tx_id: str) -> Dict[str, Any]:
        ...


@runtime_checkable
class ActionExecutor(Protocol):
    """Protocol for human-approved refund or remote OCPP action execution."""

    def execute_decision(
        self,
        action_id: int,
        decision: str,
        operator_name: str,
        note: str = "",
        idempotency_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        ...


class SimulatedOCPPConnector:
    """Default local JSON fixture adapter for OCPP 1.6 charger logs."""

    def __init__(self, ocpp_path: Optional[str] = None) -> None:
        self.ocpp_path = ocpp_path

    def get_charger_status(self, charger_id: str) -> Dict[str, Any]:
        return fetch_ocpp_charger_logs(charger_id, ocpp_path=self.ocpp_path)


class SimulatedSessionProvider:
    """Default local JSON fixture adapter for charging session telemetry."""

    def __init__(self, sessions_path: Optional[str] = None) -> None:
        self.sessions_path = sessions_path

    def get_session_telemetry(self, session_id: str) -> Dict[str, Any]:
        return fetch_charging_session_telemetry(session_id, sessions_path=self.sessions_path)


class SimulatedPaymentProvider:
    """Default local JSON fixture adapter for payment transaction records."""

    def __init__(self, payments_path: Optional[str] = None) -> None:
        self.payments_path = payments_path

    def get_payment_record(self, payment_tx_id: str) -> Dict[str, Any]:
        return fetch_payment_transaction_record(payment_tx_id, payments_path=self.payments_path)


class SimulatedActionExecutor:
    """Default simulated action executor preserving mandatory human approval."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path

    def execute_decision(
        self,
        action_id: int,
        decision: str,
        operator_name: str,
        note: str = "",
        idempotency_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        return process_operator_decision(
            action_id=action_id,
            decision=decision,
            operator_name=operator_name,
            note=note,
            db_path=self.db_path,
        )


@dataclass(frozen=True)
class ProviderBundle:
    """Container bundling diagnostic and action provider implementations."""

    mode: str
    ocpp: OCPPConnector
    sessions: SessionTelemetryProvider
    payments: PaymentGatewayProvider
    actions: ActionExecutor


def get_provider_bundle(
    mode: str = "simulated",
    ocpp_path: Optional[str] = None,
    sessions_path: Optional[str] = None,
    payments_path: Optional[str] = None,
    db_path: Optional[str] = None,
) -> ProviderBundle:
    """Return the configured provider bundle (only 'simulated' is active in this release)."""
    normalized = (mode or "simulated").strip().lower()
    if normalized != "simulated":
        raise NotImplementedError(
            f"Provider mode '{normalized}' is not configured. Live CSMS/payment adapters require provider credentials."
        )
    return ProviderBundle(
        mode="simulated",
        ocpp=SimulatedOCPPConnector(ocpp_path=ocpp_path),
        sessions=SimulatedSessionProvider(sessions_path=sessions_path),
        payments=SimulatedPaymentProvider(payments_path=payments_path),
        actions=SimulatedActionExecutor(db_path=db_path),
    )
