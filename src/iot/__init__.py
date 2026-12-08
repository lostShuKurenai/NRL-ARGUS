"""Local IoT protocol and localhost caregiver dashboard package."""

from .dashboard import CaregiverDashboardServer
from .lan_security import (
    LANSafetyAuth,
    build_optional_ssl_context,
    discover_local_lan_ip,
    format_smartphone_pairing_info,
)
from .patient_ui import PatientCommunicationController
from .protocol import (
    FORBIDDEN_TELEMETRY_KEYS,
    PATIENT_COMMUNICATION_OPTIONS,
    SUPPORTED_CAREGIVER_REQUESTS,
    CaregiverRequestRecord,
    LocalIoTStateStore,
    RequestStatus,
    TelemetryMessage,
    validate_no_forbidden_payload,
)

__all__ = [
    "CaregiverDashboardServer",
    "CaregiverRequestRecord",
    "FORBIDDEN_TELEMETRY_KEYS",
    "LANSafetyAuth",
    "LocalIoTStateStore",
    "PATIENT_COMMUNICATION_OPTIONS",
    "PatientCommunicationController",
    "RequestStatus",
    "SUPPORTED_CAREGIVER_REQUESTS",
    "TelemetryMessage",
    "build_optional_ssl_context",
    "discover_local_lan_ip",
    "format_smartphone_pairing_info",
    "validate_no_forbidden_payload",
]
