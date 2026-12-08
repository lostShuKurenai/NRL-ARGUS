"""Pluggable, non-blocking bilingual EN/HI offline speech queue for ARGUS Assist & Companion."""

from collections import deque
from dataclasses import dataclass, field
import logging
import queue
import shutil
import subprocess
import threading
import time
from typing import Callable, Deque, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Natural spoken bilingual phrases (English + Devanagari/Hindi)
SPOKEN_PHRASES_EN: Dict[str, str] = {
    "Help": "Help needed",
    "Assistance": "Help needed",
    "Emergency help": "Emergency help needed",
    "Pain": "I am in pain",
    "Water": "I need water",
    "Food": "I would like food",
    "Meal": "I would like food",
    "Toilet": "I need the toilet",
    "Washroom": "I need the washroom",
    "Medicine": "I need medicine",
    "Medicine request": "I need medicine",
    "Yes": "Yes",
    "No": "No",
    "Family": "Please call my family",
    "Repositioning": "Please help reposition",
}

SPOKEN_PHRASES_HI: Dict[str, str] = {
    "Help": "मदद चाहिए",
    "Assistance": "सहायता चाहिए",
    "Emergency help": "आपातकालीन मदद चाहिए",
    "Pain": "मुझे दर्द हो रहा है",
    "Water": "मुझे पानी चाहिए",
    "Food": "मुझे खाना चाहिए",
    "Meal": "मुझे भोजन चाहिए",
    "Toilet": "मुझे शौचालय जाना है",
    "Washroom": "मुझे शौचालय जाना है",
    "Medicine": "मुझे दवा चाहिए",
    "Medicine request": "मुझे दवा चाहिए",
    "Yes": "हाँ",
    "No": "नहीं",
    "Family": "परिवार को बुलाएं",
    "Repositioning": "कृपया करवट बदलने में मदद करें",
}

CAREGIVER_ACK_PHRASES: Dict[str, str] = {
    "en": "Someone is coming",
    "hi": "मदद आ रही है",
}

CAREGIVER_REPLY_PHRASES_HI: Dict[str, str] = {
    "Someone is coming": "मदद आ रही है",
    "Please wait": "कृपया प्रतीक्षा करें",
    "Request received": "अनुरोध प्राप्त हुआ",
    "Assistance provided": "सहायता प्रदान की गई",
}


@dataclass(frozen=True)
class SpeechBackendStatus:
    """Offline voice probing result across Arch Linux / Raspberry Pi OS backends."""

    available: bool
    backend_name: str
    binary_path: Optional[str]
    hindi_supported: bool
    detail: str
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "available": self.available,
            "backend_name": self.backend_name,
            "binary_path": self.binary_path,
            "hindi_supported": self.hindi_supported,
            "detail": self.detail,
            "warnings": list(self.warnings),
        }


def probe_offline_tts_backend() -> SpeechBackendStatus:
    """Probe offline Linux/Pi speech synthesizers without network access."""
    espeak_ng = shutil.which("espeak-ng")
    if espeak_ng:
        hi_ok = False
        try:
            proc = subprocess.run(
                [espeak_ng, "--voices=hi"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            hi_ok = proc.returncode == 0 and ("hi" in proc.stdout.lower())
        except Exception:
            hi_ok = False
        warns = () if hi_ok else ("Hindi voice 'hi' not listed by espeak-ng; English fallback active",)
        return SpeechBackendStatus(
            available=True,
            backend_name="espeak-ng",
            binary_path=espeak_ng,
            hindi_supported=hi_ok,
            detail="Offline espeak-ng available" + (" (EN/HI)" if hi_ok else " (EN)"),
            warnings=warns,
        )

    espeak = shutil.which("espeak")
    if espeak:
        return SpeechBackendStatus(
            available=True,
            backend_name="espeak",
            binary_path=espeak,
            hindi_supported=False,
            detail="Offline espeak available (EN fallback)",
            warnings=("Using espeak fallback; install espeak-ng + mbrola/hi voices for clearer Hindi",),
        )

    spd = shutil.which("spd-say")
    if spd:
        return SpeechBackendStatus(
            available=True,
            backend_name="spd-say",
            binary_path=spd,
            hindi_supported=False,
            detail="Speech Dispatcher spd-say available",
        )

    return SpeechBackendStatus(
        available=False,
        backend_name="none",
        binary_path=None,
        hindi_supported=False,
        detail="No offline TTS synthesizer installed (graceful silent fallback)",
        warnings=("Install espeak-ng on Arch Linux / Raspberry Pi OS for offline voice output",),
    )


def format_spoken_request(label: str, *, language: str = "en") -> str:
    """Return natural bilingual request phrase."""
    lang = "hi" if str(language).lower().startswith("hi") else "en"
    if lang == "hi" and label in SPOKEN_PHRASES_HI:
        return SPOKEN_PHRASES_HI[label]
    if label in SPOKEN_PHRASES_EN:
        return SPOKEN_PHRASES_EN[label]
    return f"{label} request"


def format_caregiver_ack_speech(request_type: Optional[str] = None, *, language: str = "en") -> str:
    """Return patient-reassuring announcement when caregiver acknowledges an alert."""
    lang = "hi" if str(language).lower().startswith("hi") else "en"
    base = CAREGIVER_ACK_PHRASES[lang]
    if request_type and lang == "en":
        return f"Someone is coming for {request_type}"
    return base


def format_caregiver_reply_speech(reply_text: str, *, language: str = "en") -> str:
    """Format a caregiver reply message into English or Hindi spoken phrase."""
    cleaned = " ".join(str(reply_text).split())[:140]
    lang = "hi" if str(language).lower().startswith("hi") else "en"
    if lang == "hi":
        return CAREGIVER_REPLY_PHRASES_HI.get(cleaned, cleaned)
    return cleaned


class SpeechQueueService:
    """Bounded, non-blocking worker-thread speech queue with mute, volume, and repeat suppression."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        language: str = "en",
        volume: float = 0.85,
        muted: bool = False,
        repeat_cooldown_s: float = 2.0,
        max_queue_size: int = 16,
        speak_fn: Optional[Callable[[str, str, float], bool]] = None,
        status_override: Optional[SpeechBackendStatus] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.language = "hi" if str(language).lower().startswith("hi") else "en"
        self.volume = max(0.0, min(1.0, float(volume)))
        self.muted = bool(muted)
        self.repeat_cooldown_s = max(0.0, float(repeat_cooldown_s))
        self._speak_fn = speak_fn
        self.backend_status = status_override or probe_offline_tts_backend()
        self._queue: queue.Queue[Optional[Tuple[str, str, float]]] = queue.Queue(maxsize=max(2, int(max_queue_size)))
        self._lock = threading.Lock()
        self._last_spoken_key: str = ""
        self._last_spoken_monotonic: float = -1e9
        self._seen_event_ids: Deque[str] = deque(maxlen=256)
        self._seen_event_set: set[str] = set()
        self.spoken_history: list[Dict[str, object]] = []
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if self.enabled:
            self._start_worker()

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_worker, name="argus-tts-worker", daemon=True)
        self._worker.start()

    def _dispatch_backend(self, text: str, lang: str, volume: float) -> bool:
        if self._speak_fn is not None:
            return bool(self._speak_fn(text, lang, volume))
        status = self.backend_status
        if not status.available or not status.binary_path:
            return False
        cmd: list[str]
        if status.backend_name in ("espeak-ng", "espeak"):
            amp = int(round(max(5.0, min(200.0, volume * 180.0))))
            voice = "hi" if (lang == "hi" and status.hindi_supported) else "en"
            cmd = [status.binary_path, "-v", voice, "-a", str(amp), text]
        else:
            cmd = [status.binary_path, text]
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as exc:
            logger.debug("TTS subprocess failed safely: %s", exc)
            return False

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._queue.task_done()
                break
            text, lang, vol = item
            try:
                ok = self._dispatch_backend(text, lang, vol)
                with self._lock:
                    self.spoken_history.append(
                        {"text": text, "language": lang, "volume": vol, "dispatched": bool(ok)}
                    )
                    if len(self.spoken_history) > 100:
                        self.spoken_history = self.spoken_history[-100:]
            finally:
                self._queue.task_done()

    def enqueue(
        self,
        text: str,
        *,
        language: Optional[str] = None,
        force: bool = False,
        event_id: Optional[str] = None,
        now_s: Optional[float] = None,
    ) -> bool:
        """Non-blocking enqueue with mute, empty check, event-ID dedup, and repeat suppression."""
        if not self.enabled or self.muted:
            return False
        cleaned = " ".join(str(text).split())[:160]
        if not cleaned:
            return False
        lang = ("hi" if str(language).lower().startswith("hi") else "en") if language else self.language
        now = time.monotonic() if now_s is None else float(now_s)
        dedup_key = f"{lang}:{cleaned.lower()}"
        with self._lock:
            if event_id:
                ev_k = str(event_id)
                if ev_k in self._seen_event_set:
                    return False
                if len(self._seen_event_ids) == self._seen_event_ids.maxlen:
                    old = self._seen_event_ids.popleft()
                    self._seen_event_set.discard(old)
                self._seen_event_ids.append(ev_k)
                self._seen_event_set.add(ev_k)
            if (not force) and dedup_key == self._last_spoken_key and (now - self._last_spoken_monotonic) < self.repeat_cooldown_s:
                return False
            self._last_spoken_key = dedup_key
            self._last_spoken_monotonic = now

        if self._worker is None or not self._worker.is_alive():
            self._start_worker()
        try:
            self._queue.put_nowait((cleaned, lang, self.volume))
            return True
        except queue.Full:
            # Drop oldest queued utterance to avoid blocking frame loop
            try:
                self._queue.get_nowait()
                self._queue.task_done()
                self._queue.put_nowait((cleaned, lang, self.volume))
                return True
            except queue.Empty:
                return False

    def speak_request(self, label: str, *, event_id: Optional[str] = None, language: Optional[str] = None) -> bool:
        lang = language or self.language
        return self.enqueue(format_spoken_request(label, language=lang), language=lang, event_id=event_id)

    def speak_caregiver_ack(
        self,
        request_type: Optional[str] = None,
        *,
        event_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> bool:
        lang = language or self.language
        return self.enqueue(
            format_caregiver_ack_speech(request_type, language=lang),
            language=lang,
            force=(event_id is None),
            event_id=event_id,
        )

    def speak_caregiver_reply(
        self,
        reply_text: str,
        *,
        event_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> bool:
        lang = language or self.language
        return self.enqueue(
            format_caregiver_reply_speech(reply_text, language=lang),
            language=lang,
            force=True if event_id is not None else False,
            event_id=event_id,
        )

    def speak_urgent_alert(
        self,
        event_type: str,
        *,
        event_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> bool:
        lang = "hi" if str(language or self.language).lower().startswith("hi") else "en"
        txt = (
            f"आपात सूचना: {event_type.replace('_', ' ').lower()}"
            if lang == "hi"
            else f"Urgent alert: {event_type.replace('_', ' ').lower()}"
        )
        return self.enqueue(txt, language=lang, force=True, event_id=event_id)

    def speak_reminder(
        self,
        title: str,
        spoken_text: str,
        *,
        reminder_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> bool:
        lang = language or self.language
        msg = spoken_text or title
        return self.enqueue(msg, language=lang, event_id=reminder_id)

    def set_muted(self, muted: bool) -> bool:
        self.muted = bool(muted)
        return self.muted

    def set_volume(self, volume: float) -> float:
        self.volume = max(0.0, min(1.0, float(volume)))
        return self.volume

    def flush(self, timeout_s: float = 1.5) -> None:
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=1.5)
        self._worker = None
