"""Shared ARGUS Reach Safety Event Supervisor with escalation timer and mobility locking."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from src.reach.events import (
    URGENT_SAFETY_EVENT_TYPES,
    DeviceIdentityConfig,
    EventSeverity,
    SafetyEventRecord,
    SafetyEventState,
    SafetyEventType,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

FIRST_AID_MEDICAL_DISCLAIMER = (
    "SAFETY NOTICE (NOT MEDICAL ADVICE): ARGUS Watch / Care provides assistive monitoring cues only. "
    "It does not diagnose seizures, unconsciousness, or medical emergencies. Always verify patient safety in person "
    "and follow qualified clinical / emergency protocols."
)

CLINICIAN_CARE_PLAN_PLACEHOLDER = (
    "CLINICIAN CARE PLAN PLACEHOLDER (UNAPPROVED TEMPLATE): "
    "Emergency contacts, seizure first-aid steps, and escalation rules must be completed and signed off "
    "by the patient's qualified clinician before any clinical deployment."
)


class SafetyEventSupervisor:
    """Authoritative shared safety lifecycle manager bridging Assist, Drive, Watch, Care, and Link."""

    def __init__(
        self,
        *,
        identity: Optional[DeviceIdentityConfig] = None,
        escalation_timeout_s: float = 30.0,
        dedup_window_s: float = 8.0,
        escalation_adapter: Optional[Callable[[SafetyEventRecord], str]] = None,
        on_change_cb: Optional[Callable[[SafetyEventRecord], None]] = None,
        max_events: int = 200,
    ) -> None:
        self.identity = identity or DeviceIdentityConfig()
        self.escalation_timeout_s = max(1.0, float(escalation_timeout_s))
        self.dedup_window_s = max(0.0, float(dedup_window_s))
        self._escalation_adapter = escalation_adapter
        self._on_change_cb = on_change_cb
        self.max_events = max(20, int(max_events))

        self._lock = threading.Lock()
        self._events: List[SafetyEventRecord] = []
        self._seen_event_ids: set[str] = set()
        self._estop_latched: bool = False
        self._estop_reason: Optional[str] = None
        self.escalation_log: List[Dict[str, Any]] = []

    @staticmethod
    def _default_severity(event_type: SafetyEventType) -> EventSeverity:
        if event_type in (SafetyEventType.POSSIBLE_FALL, SafetyEventType.POSSIBLE_SEIZURE, SafetyEventType.NO_RESPONSE):
            return EventSeverity.CRITICAL
        if event_type in (SafetyEventType.HELP_REQUEST, SafetyEventType.PAIN_REQUEST):
            return EventSeverity.URGENT
        return EventSeverity.WARNING

    @property
    def estop_latched(self) -> bool:
        with self._lock:
            return bool(self._estop_latched)

    @property
    def mobility_locked(self) -> bool:
        with self._lock:
            return self._compute_mobility_locked_locked()

    def _compute_mobility_locked_locked(self) -> bool:
        return any(
            ev.mobility_locked and ev.state in (SafetyEventState.ALERT_ACTIVE, SafetyEventState.ACKNOWLEDGED)
            for ev in self._events
        )

    def _prune_history_locked(self) -> None:
        history_slots = max(0, self.max_events - sum(
            ev.state != SafetyEventState.RESOLVED for ev in self._events
        ))
        kept = []
        for event in self._events:
            if event.state != SafetyEventState.RESOLVED:
                kept.append(event)
            elif history_slots:
                kept.append(event)
                history_slots -= 1
        self._events = kept

    def _compute_supervisor_state_locked(self) -> SafetyEventState:
        active = [ev for ev in self._events if ev.state == SafetyEventState.ALERT_ACTIVE]
        if active:
            return SafetyEventState.ALERT_ACTIVE
        acked = [ev for ev in self._events if ev.state == SafetyEventState.ACKNOWLEDGED]
        if acked:
            return SafetyEventState.ACKNOWLEDGED
        return SafetyEventState.NORMAL

    def is_mobility_arming_blocked(self) -> Tuple[bool, Optional[str]]:
        """Check whether active/acknowledged urgent safety events or E-STOP prevent mobility arming."""
        with self._lock:
            if self._estop_latched:
                return True, f"estop_latched:{self._estop_reason or 'manual'}"
            for ev in self._events:
                if ev.mobility_locked and ev.state in (SafetyEventState.ALERT_ACTIVE, SafetyEventState.ACKNOWLEDGED):
                    return True, f"safety_lock:{ev.event_type.value}:{ev.state.value}"
            return False, None

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        with self._lock:
            self._estop_latched = True
            self._estop_reason = str(reason)

    def clear_estop(self) -> Tuple[bool, str]:
        """Clear independent E-STOP latch; refused while an urgent safety lock remains unresolved."""
        with self._lock:
            if self._compute_mobility_locked_locked():
                return False, "blocked_by_unresolved_urgent_safety_event"
            self._estop_latched = False
            self._estop_reason = None
            return True, "cleared"

    def raise_event(
        self,
        event_type: SafetyEventType | str,
        *,
        source: str = "system",
        event_id: Optional[str] = None,
        confidence: Optional[float] = None,
        simulated: bool = False,
        note: str = "",
        now_monotonic_s: Optional[float] = None,
    ) -> Tuple[bool, str, Optional[SafetyEventRecord]]:
        """Submit a typed safety event with dedup and automatic urgent mobility locking."""
        etype = event_type if isinstance(event_type, SafetyEventType) else SafetyEventType(str(event_type))
        ev_id = str(event_id or f"sev_{uuid.uuid4().hex[:10]}")
        ts = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        sev = self._default_severity(etype)
        locks_mobility = etype in URGENT_SAFETY_EVENT_TYPES

        rec: Optional[SafetyEventRecord] = None
        cb = self._on_change_cb
        with self._lock:
            if ev_id in self._seen_event_ids:
                return False, "duplicate_event_id", None
            for existing in self._events:
                if (
                    existing.event_type == etype
                    and existing.state == SafetyEventState.ALERT_ACTIVE
                    and (ts - existing.created_monotonic_s) < self.dedup_window_s
                ):
                    return False, "duplicate_active_safety_event", existing

            rec = SafetyEventRecord(
                event_id=ev_id,
                event_type=etype,
                state=SafetyEventState.ALERT_ACTIVE,
                severity=sev,
                source=str(source),
                patient_id=self.identity.patient_id,
                device_id=self.identity.device_id,
                confidence=confidence,
                simulated=bool(simulated),
                mobility_locked=locks_mobility,
                note=str(note),
                created_utc=utc_now_iso(),
                created_monotonic_s=ts,
            )
            self._seen_event_ids.add(ev_id)
            self._events.insert(0, rec)
            self._prune_history_locked()

        if cb is not None and rec is not None:
            cb(rec)
        return True, "created", rec

    def inject_simulated_event(
        self,
        event_type: SafetyEventType | str,
        *,
        confidence: float = 0.85,
        note: str = "Operator simulated safety test",
        now_monotonic_s: Optional[float] = None,
    ) -> Tuple[bool, str, Optional[SafetyEventRecord]]:
        """Explicitly inject a clearly labelled SIMULATED event for testing & drills."""
        clean_note = note if "SIMULATED" in note.upper() else f"SIMULATED TEST: {note}"
        return self.raise_event(
            event_type,
            source="simulated_test_injector",
            confidence=confidence,
            simulated=True,
            note=clean_note,
            now_monotonic_s=now_monotonic_s,
        )

    def acknowledge_event(
        self,
        event_id: str,
        *,
        acknowledged_by: str = "caregiver",
        now_monotonic_s: Optional[float] = None,
    ) -> Tuple[str, Optional[SafetyEventRecord]]:
        """Acknowledge an active alert; urgent mobility lock remains active until explicit resolution."""
        ts = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        cb = self._on_change_cb
        target: Optional[SafetyEventRecord] = None
        status = "not_found"
        with self._lock:
            for ev in self._events:
                if ev.event_id == event_id:
                    target = ev
                    if ev.state == SafetyEventState.RESOLVED:
                        status = "already_resolved"
                    elif ev.state == SafetyEventState.ACKNOWLEDGED:
                        status = "already_acknowledged"
                    else:
                        ev.state = SafetyEventState.ACKNOWLEDGED
                        ev.acknowledged_by = str(acknowledged_by)
                        ev.acknowledged_utc = utc_now_iso()
                        ev.acknowledged_monotonic_s = ts
                        status = "acknowledged"
                    break
        if cb is not None and target is not None and status == "acknowledged":
            cb(target)
        return status, target

    def resolve_event(
        self,
        event_id: str,
        *,
        resolved_by: str = "caregiver",
        note: str = "",
        now_monotonic_s: Optional[float] = None,
    ) -> Tuple[str, Optional[SafetyEventRecord]]:
        """Explicitly resolve an alert (releases safety lock if no urgent alerts remain, leaving chair DISARMED)."""
        ts = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        cb = self._on_change_cb
        target: Optional[SafetyEventRecord] = None
        status = "not_found"
        with self._lock:
            for ev in self._events:
                if ev.event_id == event_id:
                    target = ev
                    if ev.state == SafetyEventState.RESOLVED:
                        status = "already_resolved"
                    else:
                        ev.state = SafetyEventState.RESOLVED
                        ev.resolved_by = str(resolved_by)
                        ev.resolved_utc = utc_now_iso()
                        ev.resolved_monotonic_s = ts
                        ev.resolution_note = str(note)
                        status = "resolved"
                    break
        if cb is not None and target is not None and status == "resolved":
            cb(target)
        return status, target

    def check_escalations(self, *, now_monotonic_s: Optional[float] = None) -> List[SafetyEventRecord]:
        """Trigger configurable local escalation when urgent active alerts exceed escalation_timeout_s."""
        now = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        triggered: List[SafetyEventRecord] = []
        cb = self._on_change_cb
        with self._lock:
            for ev in self._events:
                if (
                    ev.state == SafetyEventState.ALERT_ACTIVE
                    and ev.event_type in URGENT_SAFETY_EVENT_TYPES
                    and not ev.escalation_triggered
                    and (now - ev.created_monotonic_s) >= self.escalation_timeout_s
                ):
                    target = "local_pending_escalation"
                    if self._escalation_adapter is not None:
                        try:
                            target = str(self._escalation_adapter(ev))
                        except Exception as exc:
                            logger.warning("Escalation adapter error (contained locally): %s", exc)
                            target = "local_adapter_error"
                    ev.escalation_triggered = True
                    ev.escalation_utc = utc_now_iso()
                    ev.escalation_target = target
                    triggered.append(ev)
                    self.escalation_log.append(
                        {
                            "event_id": ev.event_id,
                            "event_type": ev.event_type.value,
                            "escalation_utc": ev.escalation_utc,
                            "target": target,
                            "simulated": ev.simulated,
                        }
                    )
        if cb is not None:
            for ev in triggered:
                cb(ev)
        return triggered

    def get_event(self, event_id: str) -> Optional[SafetyEventRecord]:
        with self._lock:
            return next((ev for ev in self._events if ev.event_id == event_id), None)

    def load_persisted_events(self, records: List[SafetyEventRecord]) -> None:
        with self._lock:
            for rec in records:
                if rec.event_id not in self._seen_event_ids:
                    self._seen_event_ids.add(rec.event_id)
                    self._events.append(rec)
            self._prune_history_locked()

    def snapshot(self, *, now_monotonic_s: Optional[float] = None) -> Dict[str, Any]:
        now = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        self.check_escalations(now_monotonic_s=now)
        with self._lock:
            events_d = [ev.to_dict(now_monotonic_s=now) for ev in self._events]
            urgent_active = [
                e for e in events_d if e["state"] in ("ALERT_ACTIVE", "ACKNOWLEDGED") and e["mobility_locked"]
            ]
            return {
                "state": self._compute_supervisor_state_locked().value,
                "mobility_locked": self._compute_mobility_locked_locked(),
                "estop_latched": bool(self._estop_latched),
                "estop_reason": self._estop_reason,
                "escalation_timeout_s": self.escalation_timeout_s,
                "active_urgent_count": len(urgent_active),
                "urgent_active_events": urgent_active,
                "events": events_d,
                "escalations": list(self.escalation_log[-25:]),
                "escalation_mode": "SIMULATED_LOCAL_ESCALATION_ONLY (no real phone calls or emergency dispatch)",
                "clinician_care_plan_placeholder": CLINICIAN_CARE_PLAN_PLACEHOLDER,
                "disclaimer": FIRST_AID_MEDICAL_DISCLAIMER,
            }
