"""Local software-only caregiver communication mode (isolated from movement)."""

from dataclasses import dataclass
from enum import Enum
import time
from typing import List, Optional


class CommunicationIntent(str, Enum):
    """Supported non-movement caregiver communication requests."""

    WATER = "Water"
    FOOD = "Food"
    MEDICINE = "Medicine request"
    ASSISTANCE = "Assistance"
    REPOSITION_COMFORT = "Repositioning/comfort"
    CLEAR_ALERT = "Clear alert"


@dataclass(frozen=True)
class CaregiverEvent:
    """Local software-only caregiver notification record (no external transmission)."""

    intent: CommunicationIntent
    timestamp_s: float
    confirmed: bool = True


class CaregiverCommunicator:
    """Two-step select + confirm caregiver request manager (never issues movement)."""

    def __init__(self) -> None:
        self._selected: Optional[CommunicationIntent] = None
        self._active_alert: Optional[CaregiverEvent] = None
        self._event_log: List[CaregiverEvent] = []

    @property
    def selected_intent(self) -> Optional[CommunicationIntent]:
        return self._selected

    @property
    def active_alert(self) -> Optional[CaregiverEvent]:
        return self._active_alert

    @property
    def event_log(self) -> List[CaregiverEvent]:
        return list(self._event_log)

    def select(self, intent: CommunicationIntent) -> CommunicationIntent:
        """Highlight an intent prior to explicit confirmation."""
        if not isinstance(intent, CommunicationIntent):
            raise ValueError(f"Invalid communication intent: {intent!r}")
        self._selected = intent
        return self._selected

    def confirm(self, now_s: Optional[float] = None) -> Optional[CaregiverEvent]:
        """Confirm the currently selected intent locally."""
        if self._selected is None:
            return None
        ts = time.monotonic() if now_s is None else now_s
        if self._selected == CommunicationIntent.CLEAR_ALERT:
            self._active_alert = None
            evt = CaregiverEvent(intent=CommunicationIntent.CLEAR_ALERT, timestamp_s=ts, confirmed=True)
            self._event_log.append(evt)
            self._selected = None
            return evt

        evt = CaregiverEvent(intent=self._selected, timestamp_s=ts, confirmed=True)
        self._active_alert = evt
        self._event_log.append(evt)
        self._selected = None
        return evt

    def cancel_selection(self) -> None:
        self._selected = None
