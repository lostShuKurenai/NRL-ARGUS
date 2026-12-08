"""Shared typed event schemas, module identities, health states, and error contracts for ARGUS Reach."""

from dataclasses import asdict, dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

ARGUS_REACH_SCHEMA_VERSION = "argus_reach_v1"

ARGUS_ASSIST = "ARGUS Assist"
ARGUS_DRIVE = "ARGUS Drive"
ARGUS_CARE = "ARGUS Care"
ARGUS_WATCH = "ARGUS Watch"
ARGUS_COMPANION = "ARGUS Companion"
ARGUS_LINK = "ARGUS Link"

ALL_ARGUS_MODULES: Tuple[str, ...] = (
    ARGUS_ASSIST,
    ARGUS_DRIVE,
    ARGUS_CARE,
    ARGUS_WATCH,
    ARGUS_COMPANION,
    ARGUS_LINK,
)

FORBIDDEN_REACH_PAYLOAD_KEYS = frozenset(
    {
        "image",
        "frame",
        "frame_data",
        "bgr_frame",
        "raw_landmarks",
        "face_landmarks",
        "hand_landmarks",
        "motor_pwm",
        "motor_target",
        "enable_motors",
    }
)


def utc_now_iso(epoch_s: Optional[float] = None) -> str:
    """Return ISO-8601 UTC timestamp string."""
    ts = time.time() if epoch_s is None else float(epoch_s)
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


class EventSeverity(str, Enum):
    """Severity classification across patient, care, watch, and link events."""

    INFO = "INFO"
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    URGENT = "URGENT"
    CRITICAL = "CRITICAL"


class SafetyEventType(str, Enum):
    """Typed safety and caregiver escalation events supported by ARGUS Reach."""

    HELP_REQUEST = "HELP_REQUEST"
    PAIN_REQUEST = "PAIN_REQUEST"
    POSSIBLE_FALL = "POSSIBLE_FALL"
    POSSIBLE_SEIZURE = "POSSIBLE_SEIZURE"
    NO_RESPONSE = "NO_RESPONSE"
    CAMERA_BLOCKED = "CAMERA_BLOCKED"
    CAMERA_OFFLINE = "CAMERA_OFFLINE"
    DEVICE_OFFLINE = "DEVICE_OFFLINE"


URGENT_SAFETY_EVENT_TYPES = frozenset(
    {
        SafetyEventType.HELP_REQUEST,
        SafetyEventType.PAIN_REQUEST,
        SafetyEventType.POSSIBLE_FALL,
        SafetyEventType.POSSIBLE_SEIZURE,
        SafetyEventType.NO_RESPONSE,
    }
)


class SafetyEventState(str, Enum):
    """Explicit safety lifecycle states for ARGUS Reach supervisor and Care UI."""

    NORMAL = "NORMAL"
    ALERT_ACTIVE = "ALERT_ACTIVE"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"


class ModuleHealthStatus(str, Enum):
    """Standardized module availability and degradation states."""

    OK = "OK"
    DEGRADED = "DEGRADED"
    OFFLINE = "OFFLINE"
    UNKNOWN = "UNKNOWN"
    UNAVAILABLE = "UNAVAILABLE"
    SIMULATED = "SIMULATED"


class ReachErrorCode(str, Enum):
    """Structured error codes for cross-module error reporting."""

    NONE = "NONE"
    CAMERA_BLOCKED = "CAMERA_BLOCKED"
    CAMERA_OFFLINE = "CAMERA_OFFLINE"
    TRANSPORT_OFFLINE = "TRANSPORT_OFFLINE"
    AUTH_FAILED = "AUTH_FAILED"
    STALE_MESSAGE = "STALE_MESSAGE"
    RETAINED_REJECTED = "RETAINED_REJECTED"
    DUPLICATE_EVENT = "DUPLICATE_EVENT"
    TTS_UNAVAILABLE = "TTS_UNAVAILABLE"
    HARDWARE_DISABLED = "HARDWARE_DISABLED"
    MOBILITY_LOCKED_SAFETY = "MOBILITY_LOCKED_SAFETY"


@dataclass(frozen=True)
class DeviceIdentityConfig:
    """Patient, device, and room identity attached to all ARGUS Reach messages."""

    patient_id: str = "p1"
    device_id: str = "argus-p1-chair"
    room_id: str = "room-1"
    profile_name: str = "desktop_single_device"

    def topic_prefix(self) -> str:
        return f"argus/{self.patient_id}"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def validate_no_forbidden_keys(payload: Dict[str, Any], *, context: str = "payload") -> None:
    """Reject raw image/landmark/motor control keys across event payloads."""
    bad = sorted(k for k in payload.keys() if k in FORBIDDEN_REACH_PAYLOAD_KEYS)
    if bad:
        raise ValueError(f"Forbidden key(s) in {context}: {bad}")


@dataclass(frozen=True)
class ReachEvent:
    """Shared structured event envelope across Assist, Drive, Care, Watch, Companion, and Link."""

    schema_version: str = ARGUS_REACH_SCHEMA_VERSION
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    module: str = ARGUS_ASSIST
    event_type: str = "STATUS"
    severity: EventSeverity = EventSeverity.INFO
    patient_id: str = "p1"
    device_id: str = "argus-p1-chair"
    timestamp_utc: str = field(default_factory=utc_now_iso)
    timestamp_s: float = field(default_factory=time.time)
    simulated: bool = False
    confidence: Optional[float] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    error_code: ReachErrorCode = ReachErrorCode.NONE

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty")
        validate_no_forbidden_keys(self.payload, context="ReachEvent.payload")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "module": self.module,
            "event_type": self.event_type,
            "severity": self.severity.value if isinstance(self.severity, EventSeverity) else str(self.severity),
            "patient_id": self.patient_id,
            "device_id": self.device_id,
            "timestamp_utc": self.timestamp_utc,
            "timestamp_s": float(self.timestamp_s),
            "simulated": bool(self.simulated),
            "confidence": self.confidence,
            "payload": dict(self.payload),
            "error_code": (
                self.error_code.value if isinstance(self.error_code, ReachErrorCode) else str(self.error_code)
            ),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReachEvent":
        if not isinstance(data, dict):
            raise ValueError("ReachEvent data must be a dictionary")
        payload = data.get("payload") or {}
        if not isinstance(payload, dict):
            raise ValueError("ReachEvent payload must be a dictionary")
        validate_no_forbidden_keys(payload, context="ReachEvent.from_dict")
        return cls(
            schema_version=str(data.get("schema_version", ARGUS_REACH_SCHEMA_VERSION)),
            event_id=str(data.get("event_id") or uuid.uuid4().hex[:12]),
            module=str(data.get("module", ARGUS_ASSIST)),
            event_type=str(data.get("event_type", "STATUS")),
            severity=EventSeverity(str(data.get("severity", "INFO"))),
            patient_id=str(data.get("patient_id", "p1")),
            device_id=str(data.get("device_id", "argus-p1-chair")),
            timestamp_utc=str(data.get("timestamp_utc") or utc_now_iso()),
            timestamp_s=float(data.get("timestamp_s", time.time())),
            simulated=bool(data.get("simulated", False)),
            confidence=(None if data.get("confidence") is None else float(data["confidence"])),
            payload=dict(payload),
            error_code=ReachErrorCode(str(data.get("error_code", "NONE"))),
        )


@dataclass
class SafetyEventRecord:
    """Tracked lifecycle record for an active, acknowledged, or resolved safety event."""

    event_id: str
    event_type: SafetyEventType
    state: SafetyEventState
    severity: EventSeverity
    source: str
    patient_id: str = "p1"
    device_id: str = "argus-p1-chair"
    confidence: Optional[float] = None
    simulated: bool = False
    mobility_locked: bool = False
    note: str = ""
    created_utc: str = field(default_factory=utc_now_iso)
    created_monotonic_s: float = field(default_factory=time.monotonic)
    acknowledged_utc: Optional[str] = None
    acknowledged_monotonic_s: Optional[float] = None
    acknowledged_by: Optional[str] = None
    resolved_utc: Optional[str] = None
    resolved_monotonic_s: Optional[float] = None
    resolved_by: Optional[str] = None
    resolution_note: str = ""
    escalation_triggered: bool = False
    escalation_utc: Optional[str] = None
    escalation_target: str = "none"

    def duration_seconds(self, *, now_monotonic_s: Optional[float] = None) -> float:
        now = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        end = self.resolved_monotonic_s if self.resolved_monotonic_s is not None else now
        return round(max(0.0, float(end - self.created_monotonic_s)), 2)

    def to_dict(self, *, now_monotonic_s: Optional[float] = None) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "state": self.state.value,
            "severity": self.severity.value,
            "source": self.source,
            "patient_id": self.patient_id,
            "device_id": self.device_id,
            "confidence": self.confidence,
            "simulated": bool(self.simulated),
            "mobility_locked": bool(self.mobility_locked),
            "note": self.note,
            "created_utc": self.created_utc,
            "created_monotonic_s": self.created_monotonic_s,
            "duration_s": self.duration_seconds(now_monotonic_s=now_monotonic_s),
            "acknowledged_utc": self.acknowledged_utc,
            "acknowledged_by": self.acknowledged_by,
            "resolved_utc": self.resolved_utc,
            "resolved_by": self.resolved_by,
            "resolution_note": self.resolution_note,
            "escalation_triggered": bool(self.escalation_triggered),
            "escalation_utc": self.escalation_utc,
            "escalation_target": self.escalation_target,
        }


@dataclass
class ModuleHealthReport:
    """Live availability and error status for one ARGUS Reach subsystem."""

    module: str
    status: ModuleHealthStatus = ModuleHealthStatus.UNKNOWN
    detail: str = ""
    error_code: ReachErrorCode = ReachErrorCode.NONE
    simulated: bool = False
    updated_utc: str = field(default_factory=utc_now_iso)
    updated_monotonic_s: float = field(default_factory=time.monotonic)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module": self.module,
            "status": self.status.value,
            "detail": self.detail,
            "error_code": self.error_code.value,
            "simulated": bool(self.simulated),
            "updated_utc": self.updated_utc,
            "metadata": dict(self.metadata),
        }


class ModuleHealthRegistry:
    """Thread-safe health map tracking all six ARGUS Reach modules."""

    def __init__(self, identity: Optional[DeviceIdentityConfig] = None) -> None:
        self.identity = identity or DeviceIdentityConfig()
        self._lock = threading.Lock()
        self._modules: Dict[str, ModuleHealthReport] = {
            name: ModuleHealthReport(module=name, status=ModuleHealthStatus.UNKNOWN, detail="initialized")
            for name in ALL_ARGUS_MODULES
        }

    def update(
        self,
        module: str,
        status: ModuleHealthStatus,
        *,
        detail: str = "",
        error_code: ReachErrorCode = ReachErrorCode.NONE,
        simulated: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ModuleHealthReport:
        report = ModuleHealthReport(
            module=module,
            status=status,
            detail=detail,
            error_code=error_code,
            simulated=simulated,
            updated_utc=utc_now_iso(),
            updated_monotonic_s=time.monotonic(),
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._modules[module] = report
        return report

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {k: v.to_dict() for k, v in self._modules.items()}
