"""Patient fullscreen/resizable gaze & mouse communication controller and UI renderer."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from src.camera.display import DisplayViewportTransform, draw_hud_panels
from src.iot.protocol import PATIENT_COMMUNICATION_OPTIONS, LocalIoTStateStore
from src.iot.ui_assets import (
    composite_bgra,
    load_cached_pictogram_bgra,
    render_cached_hindi_strip,
    resolve_asset_key,
)
from src.reach.speech import SpeechQueueService

logger = logging.getLogger(__name__)

SUPPORTED_UI_LAYOUTS: Tuple[str, ...] = ("focus4", "horizontal2", "diagnostic", "legacy")
EXPERIMENTAL_UI_LAYOUTS: Tuple[str, ...] = ("paginated9", "grid9")
SUPPORTED_UI_THEMES: Tuple[str, ...] = ("dark", "light", "high_contrast")
DWELL_PRESETS_S: Tuple[float, ...] = (1.0, 1.5, 2.5)

ASSIST_V3_REQUESTS: Tuple[str, ...] = (
    "Help",
    "Pain",
    "Water",
    "Food",
    "Toilet",
    "Medicine",
    "Yes",
    "No",
    "Family",
)

PAGINATED9_PAGES: Tuple[Tuple[Tuple[str, str], ...], ...] = (
    (("Help", "Help"), ("Pain", "Pain"), ("Water", "Water")),
    (("Food", "Food"), ("Toilet", "Toilet"), ("Medicine", "Medicine")),
    (("Yes", "Yes"), ("No", "No"), ("Family", "Family")),
)

SIMPLE_PATIENT_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Water", "Water"),
    ("Meal", "Meal"),
    ("Washroom", "Washroom"),
    ("Help", "Assistance"),
)

FOCUS4_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Water", "Water"),
    ("Food", "Meal"),
    ("Washroom", "Washroom"),
    ("Help", "Assistance"),
)

HORIZONTAL_PAGES: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...] = (
    (("Water", "Water"), ("Food", "Meal")),
    (("Washroom", "Washroom"), ("Help", "Assistance")),
    (("Medicine request", "Medicine request"), ("Pain", "Pain")),
    (("Repositioning", "Repositioning"), ("Emergency help", "Emergency help")),
    (("Yes", "Yes"), ("No", "No")),
    (("Family", "Family"), ("Rest Eyes", "__REST_EYES__")),
)

EXTENDED_PATIENT_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Water", "Water"),
    ("Meal", "Meal"),
    ("Washroom", "Washroom"),
    ("Medicine request", "Medicine request"),
    ("Assistance", "Assistance"),
    ("Repositioning", "Repositioning"),
    ("Pain", "Pain"),
    ("Emergency help", "Emergency help"),
    ("Keyboard", "__PAGE_KEYBOARD__"),
    ("Quick Grid", "__PAGE_QUICK__"),
    ("Cancel", "Cancel"),
)

# Bilingual labels: ASCII-safe for OpenCV Hershey fonts + Devanagari metadata for TTS/Web UI
PATIENT_LABEL_I18N: Dict[str, Dict[str, str]] = {
    "en": {
        "Water": "Water",
        "Food": "Food",
        "Meal": "Meal",
        "Toilet": "Toilet",
        "Washroom": "Washroom",
        "Help": "Help",
        "Medicine": "Medicine",
        "Medicine request": "Medicine request",
        "Assistance": "Assistance",
        "Repositioning": "Repositioning",
        "Emergency help": "Emergency help",
        "Pain": "Pain",
        "Yes": "Yes",
        "No": "No",
        "Family": "Family",
        "Cancel": "Cancel",
        "Keyboard": "Keyboard",
        "Quick Grid": "Quick Grid",
    },
    "hi": {
        "Water": "Pani / Water",
        "Food": "Bhojan / Food",
        "Meal": "Bhojan / Meal",
        "Toilet": "Shauchalay / Toilet",
        "Washroom": "Shauchalay",
        "Help": "Madad / Help",
        "Medicine": "Dava / Medicine",
        "Medicine request": "Dava / Medicine",
        "Assistance": "Sahayata / Assist",
        "Repositioning": "Karwat / Reposition",
        "Emergency help": "Aapat / Emergency",
        "Pain": "Dard / Pain",
        "Yes": "Haan / Yes",
        "No": "Nahi / No",
        "Family": "Parivar / Family",
        "Cancel": "Radd / Cancel",
        "Keyboard": "Keyboard (HI/EN)",
        "Quick Grid": "Mukhya Grid",
    },
}

PATIENT_LABEL_DEVANAGARI: Dict[str, str] = {
    "Water": "पानी",
    "Food": "भोजन",
    "Meal": "भोजन",
    "Toilet": "शौचालय",
    "Washroom": "शौचालय",
    "Help": "मदद",
    "Medicine": "दवा",
    "Medicine request": "दवा",
    "Assistance": "सहायता",
    "Repositioning": "करवट",
    "Emergency help": "आपात मदद",
    "Pain": "दर्द",
    "Yes": "हाँ",
    "No": "नहीं",
    "Family": "परिवार",
    "Cancel": "रद्द करें",
}

FOCUS4_BILINGUAL_SUB: Dict[str, str] = {
    "Water": "Pani (EN/HI)",
    "Food": "Bhojan (EN/HI)",
    "Meal": "Bhojan (EN/HI)",
    "Toilet": "Shauchalay (EN/HI)",
    "Washroom": "Shauchalay (EN/HI)",
    "Help": "Madad (EN/HI)",
    "Medicine": "Dava / Meds",
    "Medicine request": "Dava / Meds",
    "Pain": "Dard / Pain",
    "Repositioning": "Karwat / Shift",
    "Emergency help": "Aapat / Urgent",
    "Yes": "Haan / Yes",
    "No": "Nahi / No",
    "Family": "Parivar / Family",
    "Cancel": "Radd Karein",
}

ASSISTIVE_VOCABULARY: Tuple[str, ...] = (
    "WATER",
    "PLEASE",
    "PAIN",
    "MEDICINE",
    "DOCTOR",
    "NURSE",
    "HUNGRY",
    "THIRSTY",
    "WASHROOM",
    "COLD",
    "HOT",
    "LIGHTS",
    "CALL",
    "FAMILY",
    "THANK YOU",
    "REPOSITION",
    "BREATHING",
    "HELP",
)

KEYBOARD_ROWS: Tuple[Tuple[str, ...], ...] = (
    ("A", "B", "C", "D", "E", "F", "G", "H", "I"),
    ("J", "K", "L", "M", "N", "O", "P", "Q", "R"),
    ("S", "T", "U", "V", "W", "X", "Y", "Z", "SPACE"),
    ("BACK", "CLEAR", "SPEAK", "SEND", "GRID"),
)


@dataclass(frozen=True)
class PatientButton:
    """High-contrast grid button in normalized [0, 1] screen coordinates."""

    label: str
    index: int
    x1: float
    y1: float
    x2: float
    y2: float
    is_cancel: bool = False
    is_emergency: bool = False
    request_type: Optional[str] = None

    def contains(self, x_norm: float, y_norm: float, *, margin: float = 0.0) -> bool:
        m = max(0.0, float(margin))
        return (self.x1 - m) <= x_norm <= (self.x2 + m) and (self.y1 - m) <= y_norm <= (self.y2 + m)


def build_focus4_buttons(
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.045,
    bottom_margin: float = 0.955,
) -> Tuple[PatientButton, ...]:
    """Build 4 high-contrast equal-size tiles covering >95% of usable focus area."""
    mx = 0.012
    usable_w = 1.0 - 2.0 * mx
    usable_h = max(0.3, float(bottom_margin) - float(top_margin))
    gap_x = 0.012
    gap_y = 0.014
    if pending_confirmation is not None:
        bw = (usable_w - gap_x) * 0.5
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=top_margin + usable_h,
                is_cancel=False,
                is_emergency=(pending_confirmation in ("Help", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=top_margin + usable_h,
                is_cancel=True,
                is_emergency=False,
                request_type="__CANCEL_PENDING__",
            ),
        )
    bw = (usable_w - gap_x) * 0.5
    bh = (usable_h - gap_y) * 0.5
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(FOCUS4_OPTIONS):
        r, c = idx // 2, idx % 2
        x1 = mx + c * (bw + gap_x)
        y1 = top_margin + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_cancel=False,
                is_emergency=(label == "Help"),
                request_type=req_type,
            )
        )
    return tuple(buttons)


def build_horizontal2_buttons(
    page_index: int = 0,
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.145,
    bottom_margin: float = 0.885,
) -> Tuple[PatientButton, ...]:
    """Build 2 side-by-side full-height targets with center resting gap requiring zero vertical eye sweep."""
    mx = 0.02
    gap_x = 0.06
    bw = (1.0 - 2.0 * mx - gap_x) * 0.5
    if pending_confirmation is not None:
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=bottom_margin,
                is_cancel=False,
                is_emergency=(pending_confirmation in ("Help", "Pain", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=bottom_margin,
                is_cancel=True,
                is_emergency=False,
                request_type="__CANCEL_PENDING__",
            ),
        )
    pair = HORIZONTAL_PAGES[int(page_index) % len(HORIZONTAL_PAGES)]
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(pair):
        x1 = mx + idx * (bw + gap_x)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=top_margin,
                x2=x1 + bw,
                y2=bottom_margin,
                is_cancel=(req_type == "__REST_EYES__"),
                is_emergency=(label in ("Help", "Pain", "Emergency help")),
                request_type=req_type,
            )
        )
    return tuple(buttons)


def build_paginated9_buttons(
    page_index: int = 0,
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.145,
    bottom_margin: float = 0.885,
) -> Tuple[PatientButton, ...]:
    """Build accessible paginated 9-request layout: 3 large request tiles per page + Next Page tile."""
    mx = 0.02
    usable_w = 1.0 - 2.0 * mx
    usable_h = max(0.35, float(bottom_margin) - float(top_margin))
    gap_x = 0.018
    if pending_confirmation is not None:
        bw = (usable_w - gap_x) * 0.5
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=bottom_margin,
                is_emergency=(pending_confirmation in ("Help", "Pain", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=bottom_margin,
                is_cancel=True,
                request_type="__CANCEL_PENDING__",
            ),
        )

    page = PAGINATED9_PAGES[int(page_index) % len(PAGINATED9_PAGES)]
    top_h = usable_h * 0.74
    nav_h = usable_h * 0.21
    gap_y = usable_h * 0.05
    bw = (usable_w - 2.0 * gap_x) / 3.0
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(page):
        x1 = mx + idx * (bw + gap_x)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=top_margin,
                x2=x1 + bw,
                y2=top_margin + top_h,
                is_emergency=(label in ("Help", "Pain", "Emergency help")),
                request_type=req_type,
            )
        )
    nav_y1 = top_margin + top_h + gap_y
    half_w = (usable_w - gap_x) * 0.5
    buttons.append(
        PatientButton(
            label="Next Page",
            index=3,
            x1=mx,
            y1=nav_y1,
            x2=mx + half_w,
            y2=nav_y1 + nav_h,
            request_type="__NEXT_PAGE__",
        )
    )
    buttons.append(
        PatientButton(
            label="Rest Eyes",
            index=4,
            x1=mx + half_w + gap_x,
            y1=nav_y1,
            x2=mx + 2 * half_w + gap_x,
            y2=nav_y1 + nav_h,
            is_cancel=True,
            request_type="__REST_EYES__",
        )
    )
    return tuple(buttons)


def build_experimental_grid9_buttons(
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.145,
    bottom_margin: float = 0.885,
) -> Tuple[PatientButton, ...]:
    """Build guarded 3x3 experimental 9-tile grid (disabled for gaze unless multi-point calibrated)."""
    mx = 0.03
    usable_w = 1.0 - 2.0 * mx
    usable_h = max(0.35, float(bottom_margin) - float(top_margin))
    gap_x = 0.02
    gap_y = 0.022
    if pending_confirmation is not None:
        bw = (usable_w - gap_x) * 0.5
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=bottom_margin,
                is_emergency=(pending_confirmation in ("Help", "Pain", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=bottom_margin,
                is_cancel=True,
                request_type="__CANCEL_PENDING__",
            ),
        )
    bw = (usable_w - 2.0 * gap_x) / 3.0
    bh = (usable_h - 2.0 * gap_y) / 3.0
    buttons: List[PatientButton] = []
    for idx, label in enumerate(ASSIST_V3_REQUESTS):
        r, c = idx // 3, idx % 3
        x1 = mx + c * (bw + gap_x)
        y1 = top_margin + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_emergency=(label in ("Help", "Pain", "Emergency help")),
                request_type=label,
            )
        )
    return tuple(buttons)


def build_patient_grid_buttons(*, simple_mode: bool = False) -> Tuple[PatientButton, ...]:
    """Build large high-contrast buttons (4 extra-large 2x2 or 8 full 4x2)."""
    buttons: List[PatientButton] = []
    if simple_mode:
        cols, rows = 2, 2
        mx, my = 0.05, 0.19
        usable_w = 1.0 - 2 * mx
        usable_h = 0.65
        gap_x, gap_y = 0.04, 0.045
        bw = (usable_w - (cols - 1) * gap_x) / cols
        bh = (usable_h - (rows - 1) * gap_y) / rows
        for idx, (label, req_type) in enumerate(SIMPLE_PATIENT_OPTIONS):
            r = idx // cols
            c = idx % cols
            x1 = mx + c * (bw + gap_x)
            y1 = my + r * (bh + gap_y)
            buttons.append(
                PatientButton(
                    label=label,
                    index=idx,
                    x1=x1,
                    y1=y1,
                    x2=x1 + bw,
                    y2=y1 + bh,
                    is_cancel=False,
                    is_emergency=(label == "Help"),
                    request_type=req_type,
                )
            )
        return tuple(buttons)

    cols, rows = 4, 2
    mx, my = 0.035, 0.165
    usable_w = 1.0 - 2 * mx
    usable_h = 0.67
    gap_x, gap_y = 0.022, 0.035
    bw = (usable_w - (cols - 1) * gap_x) / cols
    bh = (usable_h - (rows - 1) * gap_y) / rows
    for idx, label in enumerate(PATIENT_COMMUNICATION_OPTIONS):
        r = idx // cols
        c = idx % cols
        x1 = mx + c * (bw + gap_x)
        y1 = my + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_cancel=(label == "Cancel"),
                is_emergency=(label == "Emergency help"),
                request_type=None if label == "Cancel" else label,
            )
        )
    return tuple(buttons)


def build_extended_grid_buttons(
    custom_phrases: Tuple[str, ...] = (),
) -> Tuple[PatientButton, ...]:
    """Build 4x3+ extended assistive grid including Pain and custom quick phrases."""
    entries: List[Tuple[str, str]] = list(EXTENDED_PATIENT_OPTIONS)
    # Insert up to 1-5 custom phrases before Navigation/Cancel buttons
    nav_tail = entries[-3:]
    head = entries[:-3]
    for phrase in custom_phrases[:4]:
        clean = " ".join(str(phrase).split())[:36]
        if clean and all(existing[0] != clean for existing in head):
            head.append((clean, f"Custom: {clean}"))
    combined = head + nav_tail
    cols = 4
    rows = max(3, int(math.ceil(len(combined) / cols)))
    mx, my = 0.035, 0.16
    usable_w = 1.0 - 2 * mx
    usable_h = 0.69
    gap_x, gap_y = 0.02, 0.025
    bw = (usable_w - (cols - 1) * gap_x) / cols
    bh = (usable_h - (rows - 1) * gap_y) / rows
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(combined):
        r = idx // cols
        c = idx % cols
        x1 = mx + c * (bw + gap_x)
        y1 = my + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_cancel=(label == "Cancel"),
                is_emergency=(label in ("Emergency help", "Pain")),
                request_type=None if label == "Cancel" else req_type,
            )
        )
    return tuple(buttons)


def build_keyboard_buttons(suggestions: Tuple[str, ...] = ()) -> Tuple[PatientButton, ...]:
    """Build gaze-accessible virtual keyboard tiles plus top word suggestions."""
    buttons: List[PatientButton] = []
    idx = 0
    # Top suggestion bar (up to 3 tiles)
    sug_list = list(suggestions[:3])
    while len(sug_list) < 3:
        sug_list.append("")
    mx, gap_x = 0.035, 0.015
    usable_w = 1.0 - 2 * mx
    sw = (usable_w - 2 * gap_x) / 3.0
    for s_i, sug in enumerate(sug_list):
        if not sug:
            continue
        x1 = mx + s_i * (sw + gap_x)
        buttons.append(
            PatientButton(
                label=f"SUG:{sug}",
                index=idx,
                x1=x1,
                y1=0.225,
                x2=x1 + sw,
                y2=0.305,
                request_type=f"__KB_SUG__:{sug}",
            )
        )
        idx += 1

    start_y = 0.325
    row_h = 0.112
    gap_y = 0.014
    for r_idx, row in enumerate(KEYBOARD_ROWS):
        cols = len(row)
        bw = (usable_w - (cols - 1) * gap_x) / cols
        y1 = start_y + r_idx * (row_h + gap_y)
        for c_idx, key_lbl in enumerate(row):
            x1 = mx + c_idx * (bw + gap_x)
            buttons.append(
                PatientButton(
                    label=key_lbl,
                    index=idx,
                    x1=x1,
                    y1=y1,
                    x2=x1 + bw,
                    y2=y1 + row_h,
                    is_cancel=(key_lbl == "CLEAR"),
                    is_emergency=(key_lbl == "SEND"),
                    request_type=f"__KB_KEY__:{key_lbl}",
                )
            )
            idx += 1
    return tuple(buttons)


def speak_local_tts(text: str) -> bool:
    """Best-effort non-blocking local Linux TTS (espeak-ng / spd-say); returns False if absent."""
    cleaned = " ".join(str(text).split())[:120]
    if not cleaned:
        return False
    for binary in ("spd-say", "espeak-ng", "espeak"):
        if shutil.which(binary):
            try:
                subprocess.Popen(
                    [binary, cleaned],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            except Exception:
                return False
    return False


class PatientCommunicationController:
    """Manages dwell selection, confirmation, duplicate guard, IoT delivery, and caregiver feedback."""

    def __init__(
        self,
        *,
        dwell_seconds: float = 1.5,
        iot_store: Optional[LocalIoTStateStore] = None,
        dashboard_url: Optional[str] = None,
        enable_tts: bool = False,
        tts_fn: Optional[Callable[[str], bool]] = None,
        speech_service: Optional[SpeechQueueService] = None,
        simple_mode: bool = False,
        language: str = "en",
        theme: str = "dark",
        font_scale: float = 1.0,
        ui_page: str = "quick_grid",
        layout_mode: str = "legacy",
        auto_scan_pages: bool = True,
        horizontal_scan_interval_s: float = 4.5,
        show_pip: bool = False,
        custom_phrases: Optional[List[str]] = None,
        favorites: Optional[List[str]] = None,
        auth_token: Optional[str] = None,
    ) -> None:
        self.simple_mode: bool = bool(simple_mode)
        self.language: str = language if language in PATIENT_LABEL_I18N else "en"
        t_clean = str(theme).strip().lower()
        self.theme: str = t_clean if t_clean in SUPPORTED_UI_THEMES else "dark"
        self.font_scale: float = max(0.75, min(float(font_scale), 1.5))
        self.ui_page: str = ui_page if ui_page in ("quick_grid", "extended_grid", "keyboard") else "quick_grid"
        lmode = str(layout_mode).strip().lower()
        self.layout_mode: str = lmode if lmode in SUPPORTED_UI_LAYOUTS + EXPERIMENTAL_UI_LAYOUTS else "legacy"
        self.horizontal_page_index: int = 0
        self.auto_scan_pages: bool = bool(auto_scan_pages)
        self.horizontal_scan_interval_s: float = max(1.5, float(horizontal_scan_interval_s))
        self.show_pip: bool = bool(show_pip)
        self._scan_elapsed_s: float = 0.0
        self.hysteresis_margin_norm: float = 0.025
        self.min_gaze_confidence: float = 0.45
        self._rearm_cooldown_remaining_s: float = 0.0
        self.custom_phrases: List[str] = [str(p) for p in (custom_phrases or [])]
        self.favorites: List[str] = [str(f) for f in (favorites or [])]
        self.usage_counts: Dict[str, int] = {}
        self.composed_sentence: str = ""
        self.communication_history: List[Dict[str, Any]] = []
        self.dwell_seconds = max(0.5, min(float(dwell_seconds), 4.0))
        self.iot_store = iot_store
        self.dashboard_url = dashboard_url.rstrip("/") if dashboard_url else None
        self.auth_token: Optional[str] = str(auth_token) if auth_token else None
        self.enable_tts = bool(enable_tts)
        self._has_custom_tts_fn = tts_fn is not None
        self._tts_fn = tts_fn or speak_local_tts
        self.speech_service: Optional[SpeechQueueService] = speech_service
        if self.speech_service is None and self.enable_tts and not self._has_custom_tts_fn:
            self.speech_service = SpeechQueueService(enabled=True, language=self.language)

        self.rest_eyes_mode: bool = False
        self.rest_eyes_reason: Optional[str] = None
        self.experimental_grid9_calibrated: bool = False
        self.calibration_quality: str = "UNKNOWN"
        self.tracking_available: bool = True
        self.gaze_confidence: float = 1.0
        self.active_nav_section: str = "Ask"
        self.latest_reply_message: Optional[str] = None
        self._last_reply_id: Optional[str] = None

        self.hovered_label: Optional[str] = None
        self.candidate_label: Optional[str] = None
        self.dwell_elapsed_s: float = 0.0
        self.pending_confirmation: Optional[str] = None
        self.buttons = self._rebuild_buttons()
        self.active_request_id: Optional[str] = None
        self.active_request_type: Optional[str] = None
        self.active_request_status: str = "NONE"
        self.active_request_timestamp: str = ""
        self.caregiver_feedback: str = "Ready. Dwell on an option for 1.5s, then confirm."
        self.connection_status: str = "LOCAL_ONLY" if iot_store is None and dashboard_url is None else "DISCONNECTED"
        self.allow_gaze_selection: bool = True
        self.gaze_blocked_reason: Optional[str] = None
        self._offline_request_queue: List[Dict[str, str]] = []
        self._last_ack_announced_id: Optional[str] = None
        self._last_rest_resume_seq: int = 0
        self._remote_safety_locked: bool = False
        self._last_poll_s: float = 0.0

    def _rebuild_buttons(self) -> Tuple[PatientButton, ...]:
        if getattr(self, "layout_mode", "legacy") == "focus4":
            return build_focus4_buttons(pending_confirmation=getattr(self, "pending_confirmation", None))
        if getattr(self, "layout_mode", "legacy") == "horizontal2":
            return build_horizontal2_buttons(
                getattr(self, "horizontal_page_index", 0),
                pending_confirmation=getattr(self, "pending_confirmation", None),
            )
        if getattr(self, "layout_mode", "legacy") == "paginated9":
            return build_paginated9_buttons(
                getattr(self, "horizontal_page_index", 0),
                pending_confirmation=getattr(self, "pending_confirmation", None),
            )
        if getattr(self, "layout_mode", "legacy") == "grid9":
            return build_experimental_grid9_buttons(
                pending_confirmation=getattr(self, "pending_confirmation", None),
            )
        if self.ui_page == "extended_grid":
            return build_extended_grid_buttons(tuple(self.custom_phrases))
        if self.ui_page == "keyboard":
            return build_keyboard_buttons(self.predict_next_words())
        return build_patient_grid_buttons(simple_mode=self.simple_mode)

    def set_layout_mode(self, mode: str) -> str:
        """Explicitly switch between focus4, horizontal2, diagnostic, and legacy layouts."""
        m = str(mode).strip().lower()
        self.layout_mode = m if m in SUPPORTED_UI_LAYOUTS + EXPERIMENTAL_UI_LAYOUTS else "legacy"
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None
        self._scan_elapsed_s = 0.0
        self.buttons = self._rebuild_buttons()
        return self.layout_mode

    def cycle_layout_mode(self, *, include_experimental: bool = False) -> str:
        """Cycle accessible layouts cleanly (optionally including paginated9 for full 9 requests)."""
        order: Tuple[str, ...] = (
            ("focus4", "horizontal2", "paginated9", "diagnostic", "legacy")
            if include_experimental
            else SUPPORTED_UI_LAYOUTS
        )
        idx = order.index(self.layout_mode) if self.layout_mode in order else -1
        return self.set_layout_mode(order[(idx + 1) % len(order)])

    def next_horizontal_page(self) -> int:
        """Advance to the next communication page (horizontal2 or paginated9)."""
        page_count = len(PAGINATED9_PAGES) if self.layout_mode == "paginated9" else len(HORIZONTAL_PAGES)
        self.horizontal_page_index = (self.horizontal_page_index + 1) % page_count
        self._scan_elapsed_s = 0.0
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        if self.layout_mode in ("horizontal2", "paginated9"):
            self.buttons = self._rebuild_buttons()
        return self.horizontal_page_index

    def set_experimental_grid9_calibrated(
        self,
        ok: bool,
        *,
        calibration_point_count: int = 0,
        source: str = "unknown",
    ) -> bool:
        """Unlock experimental 3x3 gaze only with >= 9 calibrated targets; 4-quadrant never unlocks it."""
        src = str(source).strip().lower()
        is_4quad = ("4quad" in src) or ("quadrant" in src) or (int(calibration_point_count) <= 4)
        if ok and (not is_4quad) and int(calibration_point_count) >= 9:
            self.experimental_grid9_calibrated = True
        else:
            self.experimental_grid9_calibrated = False
        return self.experimental_grid9_calibrated

    def is_grid9_gaze_ready(self) -> bool:
        """Return whether experimental 9-tile gaze selection is safe to enable."""
        return bool(self.experimental_grid9_calibrated)

    def enter_rest_eyes(self, reason: str = "patient_rest") -> bool:
        """Disable gaze selection calmly until explicit non-gaze resume."""
        self.rest_eyes_mode = True
        self.rest_eyes_reason = str(reason)
        self.hovered_label = None
        self.candidate_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None
        if self.layout_mode in ("focus4", "horizontal2", "paginated9", "grid9"):
            self.buttons = self._rebuild_buttons()
        self.caregiver_feedback = "REST EYES MODE ACTIVE — Gaze paused. Press [Z], Space, or Caregiver Resume."
        return True

    def exit_rest_eyes(self, *, trigger: str = "non_gaze_user", source: str = "keyboard") -> bool:
        """Resume from Rest Eyes; strictly ignores gaze triggers."""
        if str(trigger).strip().lower() == "gaze":
            return False
        self.rest_eyes_mode = False
        self.rest_eyes_reason = None
        self.hovered_label = None
        self.candidate_label = None
        self.dwell_elapsed_s = 0.0
        self._rearm_cooldown_remaining_s = 0.50
        self.caregiver_feedback = f"Resumed from Rest Eyes ({source}). Ready."
        return True

    def toggle_rest_eyes(self, *, source: str = "keyboard") -> bool:
        if self.rest_eyes_mode:
            self.exit_rest_eyes(trigger="non_gaze_user", source=source)
        else:
            self.enter_rest_eyes(reason=f"{source}_toggle")
        return self.rest_eyes_mode

    def set_dwell_preset(self, preset_s: float) -> float:
        """Snap dwell timer to nearest supported preset (1.0s, 1.5s, 2.5s)."""
        val = float(preset_s)
        best = min(DWELL_PRESETS_S, key=lambda p: abs(p - val))
        self.dwell_seconds = best
        return self.dwell_seconds

    def cycle_dwell_preset(self) -> float:
        """Cycle through standard dwell presets (1.0s -> 1.5s -> 2.5s)."""
        cur = min(DWELL_PRESETS_S, key=lambda p: abs(p - self.dwell_seconds))
        nxt = DWELL_PRESETS_S[(DWELL_PRESETS_S.index(cur) + 1) % len(DWELL_PRESETS_S)]
        self.dwell_seconds = nxt
        return self.dwell_seconds

    def set_tts_muted(self, muted: bool) -> bool:
        if self.speech_service is not None:
            return self.speech_service.set_muted(muted)
        return bool(muted)

    def set_tts_volume(self, volume: float) -> float:
        if self.speech_service is not None:
            return self.speech_service.set_volume(volume)
        return max(0.0, min(1.0, float(volume)))

    def shutdown(self) -> None:
        if self.speech_service is not None:
            self.speech_service.stop()

    def toggle_auto_scan(self) -> bool:
        """Toggle automatic page scanning in HORIZONTAL_2 mode."""
        self.auto_scan_pages = not self.auto_scan_pages
        self._scan_elapsed_s = 0.0
        return self.auto_scan_pages

    def display_label(self, label: str) -> str:
        """Translate known grid labels to active UI language while preserving custom strings."""
        if label.startswith("SUG:"):
            return label[4:]
        return PATIENT_LABEL_I18N.get(self.language, {}).get(label, label)

    def set_language(self, language: str) -> str:
        self.language = "hi" if str(language).lower().startswith("hi") else "en"
        return self.language

    def set_theme(self, theme: str) -> str:
        t_clean = str(theme).strip().lower()
        self.theme = t_clean if t_clean in SUPPORTED_UI_THEMES else "dark"
        return self.theme

    def toggle_theme(self) -> str:
        idx = SUPPORTED_UI_THEMES.index(self.theme) if self.theme in SUPPORTED_UI_THEMES else 0
        return self.set_theme(SUPPORTED_UI_THEMES[(idx + 1) % len(SUPPORTED_UI_THEMES)])

    def toggle_pip(self) -> bool:
        """Toggle small webcam picture-in-picture overlay visibility (off by default)."""
        self.show_pip = not bool(self.show_pip)
        return self.show_pip

    def set_font_scale(self, scale: float) -> float:
        self.font_scale = round(max(0.75, min(float(scale), 1.5)), 2)
        return self.font_scale

    def set_ui_page(self, ui_page: str) -> str:
        self.ui_page = ui_page if ui_page in ("quick_grid", "extended_grid", "keyboard") else "quick_grid"
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None
        self.buttons = self._rebuild_buttons()
        return self.ui_page

    def add_custom_phrase(self, phrase: str) -> bool:
        clean = " ".join(str(phrase).split())[:48]
        if not clean:
            return False
        if clean not in self.custom_phrases:
            self.custom_phrases.append(clean)
            if self.ui_page == "extended_grid":
                self.buttons = self._rebuild_buttons()
        return True

    def toggle_favorite(self, label: str) -> bool:
        if label in self.favorites:
            self.favorites.remove(label)
            return False
        self.favorites.append(label)
        return True

    def record_usage(self, item: str) -> int:
        key = str(item).strip()
        if not key:
            return 0
        self.usage_counts[key] = int(self.usage_counts.get(key, 0)) + 1
        return self.usage_counts[key]

    def predict_next_words(self, prefix: Optional[str] = None, *, limit: int = 3) -> Tuple[str, ...]:
        """Local deterministic word/phrase predictor ranked by user frequency + lexicon."""
        src_text = self.composed_sentence if prefix is None else str(prefix)
        tokens = src_text.rstrip().split(" ") if src_text and not src_text.endswith(" ") else []
        frag = tokens[-1].upper() if tokens else ""
        candidates = list(
            dict.fromkeys(
                [p.upper() for p in self.favorites]
                + [p.upper() for p in self.custom_phrases]
                + list(ASSISTIVE_VOCABULARY)
            )
        )
        if frag:
            matched = [w for w in candidates if w.startswith(frag) and w != frag]
        else:
            matched = list(candidates)
        matched.sort(key=lambda w: (-int(self.usage_counts.get(w, 0)), candidates.index(w)))
        return tuple(matched[: max(1, int(limit))])

    def set_simple_mode(self, enabled: bool) -> None:
        self.simple_mode = bool(enabled)
        self.buttons = self._rebuild_buttons()
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None

    def set_gaze_selection_allowed(self, allowed: bool, reason: Optional[str] = None) -> None:
        self.allow_gaze_selection = bool(allowed)
        self.gaze_blocked_reason = None if allowed else (reason or "Gaze calibration invalid")
        if not allowed:
            self.hovered_label = None
            self.dwell_elapsed_s = 0.0

    def adjust_dwell(self, delta_s: float) -> float:
        self.dwell_seconds = round(max(0.5, min(self.dwell_seconds + float(delta_s), 4.0)), 2)
        return self.dwell_seconds

    def cancel_pending(self) -> None:
        was_pending = self.pending_confirmation is not None
        self.pending_confirmation = None
        self.dwell_elapsed_s = 0.0
        self.hovered_label = None
        self._scan_elapsed_s = 0.0
        self._rearm_cooldown_remaining_s = 0.60 if was_pending else 0.0
        if self.layout_mode in ("focus4", "horizontal2", "paginated9", "grid9"):
            self.buttons = self._rebuild_buttons()
        self.caregiver_feedback = "Selection cancelled."

    def _speak(self, text: str) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.enqueue(text, language=self.language)
        else:
            self._tts_fn(text)

    def _speak_request(self, label: str, *, event_id: Optional[str] = None) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.speak_request(label, event_id=event_id, language=self.language)
        else:
            self._tts_fn(f"{label} request sent")

    def _speak_caregiver_ack(self, request_type: Optional[str], *, event_id: Optional[str] = None) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.speak_caregiver_ack(request_type, event_id=event_id, language=self.language)
        else:
            self._tts_fn(
                f"Caregiver acknowledged {request_type}. Someone is coming."
                if request_type
                else "Caregiver acknowledged. Someone is coming."
            )

    def _speak_caregiver_reply(self, reply_text: str, *, event_id: Optional[str] = None) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.speak_caregiver_reply(reply_text, event_id=event_id, language=self.language)
        else:
            self._tts_fn(str(reply_text))

    def _submit_to_iot(self, request_type: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        if self.iot_store is not None:
            accepted, reason, rec = self.iot_store.submit_request(
                request_type, source="patient_communication_ui"
            )
            return accepted, reason, rec.to_dict() if rec else None

        if self.dashboard_url:
            payload = json.dumps(
                {"request_type": request_type, "source": "patient_communication_ui"}
            ).encode("utf-8")
            hdrs = {"Content-Type": "application/json"}
            if self.auth_token:
                hdrs["Authorization"] = f"Bearer {self.auth_token}"
            req = Request(
                f"{self.dashboard_url}/api/requests",
                data=payload,
                headers=hdrs,
                method="POST",
            )
            try:
                with urlopen(req, timeout=1.5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.connection_status = "CONNECTED"
                    return bool(body.get("accepted")), str(body.get("reason", "ok")), body.get("request")
            except HTTPError as err:
                with err:
                    body = json.loads(err.read().decode("utf-8"))
                    self.connection_status = "CONNECTED"
                    return False, str(body.get("reason", f"http_{err.code}")), body.get("request")
            except (URLError, TimeoutError, OSError):
                self.connection_status = "DISCONNECTED"
                if not any(q.get("request_type") == request_type for q in self._offline_request_queue):
                    import uuid

                    self._offline_request_queue.append(
                        {
                            "request_id": f"off_{uuid.uuid4().hex[:10]}",
                            "request_type": request_type,
                            "source": "patient_communication_ui",
                        }
                    )
                self.caregiver_feedback = (
                    f"OFFLINE QUEUED ({len(self._offline_request_queue)}): '{request_type}' will send on reconnect."
                )
                return False, "dashboard_disconnected", None

        return False, "no_iot_backend_configured", None

    def _record_history(self, text: str, *, kind: str, status: str) -> None:
        self.communication_history.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "text": str(text),
                "kind": kind,
                "status": status,
            }
        )
        if len(self.communication_history) > 100:
            self.communication_history = self.communication_history[-100:]

    def _handle_keyboard_trigger(self, btn_obj: Optional[PatientButton], label: str) -> None:
        self.dwell_elapsed_s = 0.0
        req_type = btn_obj.request_type if btn_obj is not None else f"__KB_KEY__:{label}"
        if req_type and req_type.startswith("__KB_SUG__:"):
            word = req_type.split(":", 1)[1]
            tokens = self.composed_sentence.rstrip().split(" ") if self.composed_sentence.strip() else []
            if tokens and not self.composed_sentence.endswith(" "):
                tokens[-1] = word
            else:
                tokens.append(word)
            self.composed_sentence = " ".join(tokens) + " "
            self.record_usage(word)
            self.buttons = self._rebuild_buttons()
            self.caregiver_feedback = f"Inserted '{word}' -> '{self.composed_sentence.strip()}'"
            return

        key_name = req_type.split(":", 1)[1] if (req_type and ":" in req_type) else label
        if key_name == "GRID":
            self.set_ui_page("quick_grid")
            return
        if key_name == "SPACE":
            if self.composed_sentence and not self.composed_sentence.endswith(" "):
                last_word = self.composed_sentence.strip().split(" ")[-1].upper()
                if last_word:
                    self.record_usage(last_word)
                self.composed_sentence += " "
        elif key_name == "BACK":
            self.composed_sentence = self.composed_sentence[:-1]
        elif key_name == "CLEAR":
            self.composed_sentence = ""
            self.caregiver_feedback = "Keyboard buffer cleared."
        elif key_name == "SPEAK":
            spoken = self.composed_sentence.strip()
            if spoken:
                self._speak(spoken)
                self._record_history(spoken, kind="tts", status="SPOKEN")
                self.caregiver_feedback = f"Spoken: '{spoken}'"
        elif key_name == "SEND":
            msg = self.composed_sentence.strip()
            if msg:
                accepted, reason, req_obj = self._submit_to_iot(f"Custom: {msg}")
                status_txt = str(req_obj["status"]) if (accepted and req_obj) else reason.upper()
                self._record_history(msg, kind="keyboard_send", status=status_txt)
                if accepted and req_obj is not None:
                    self.active_request_id = str(req_obj["request_id"])
                    self.active_request_type = str(req_obj["request_type"])
                    self.active_request_status = str(req_obj["status"])
                    self.active_request_timestamp = str(req_obj["timestamp_utc"])
                    self.caregiver_feedback = f"SENT '{msg}' ({self.active_request_id})"
                    self._speak(msg)
                    self.composed_sentence = ""
                else:
                    self.caregiver_feedback = f"Keyboard send status ({reason}): '{msg}'"
        else:
            self.composed_sentence += key_name
        self.buttons = self._rebuild_buttons()

    def trigger_button(self, label: str) -> None:
        """Handle a completed dwell or explicit keyboard/click trigger on a tile."""
        btn_obj = next((b for b in self.buttons if b.label == label), None)
        if btn_obj is not None and btn_obj.request_type == "__NEXT_PAGE__":
            pg = self.next_horizontal_page()
            self.caregiver_feedback = f"Page -> {pg + 1}"
            return
        if btn_obj is not None and btn_obj.request_type == "__REST_EYES__":
            self.enter_rest_eyes(reason="patient_tile")
            return
        if btn_obj is not None and btn_obj.request_type == "__CANCEL_PENDING__":
            self.cancel_pending()
            self._speak("Cancelled")
            return
        if btn_obj is not None and btn_obj.request_type == "__CONFIRM_PENDING__" and self.pending_confirmation is not None:
            label = self.pending_confirmation
            btn_obj = None
        if btn_obj is not None and btn_obj.request_type in ("__PAGE_KEYBOARD__", "__PAGE_QUICK__"):
            self.set_ui_page("keyboard" if btn_obj.request_type == "__PAGE_KEYBOARD__" else "quick_grid")
            return
        if self.ui_page == "keyboard" or (
            btn_obj is not None and btn_obj.request_type and btn_obj.request_type.startswith(("__KB_KEY__:", "__KB_SUG__:"))
        ):
            self._handle_keyboard_trigger(btn_obj, label)
            return

        if label == "Cancel":
            self.cancel_pending()
            self._speak("Cancelled")
            return

        if self.pending_confirmation != label:
            self.pending_confirmation = label
            self.dwell_elapsed_s = 0.0
            self.hovered_label = None
            if self.layout_mode in ("focus4", "horizontal2", "paginated9", "grid9"):
                self.buttons = self._rebuild_buttons()
            self.caregiver_feedback = f"Confirm '{label}'? Dwell again on {label} (or Enter) to send, or Cancel."
            self._speak(f"Confirm {self.display_label(label)}?")
            return

        # Confirmed second step -> map display label (e.g. 'Help'/'Food' -> 'Assistance'/'Meal') and transmit
        req_payload_type = (btn_obj.request_type if btn_obj and btn_obj.request_type else label)
        if self.layout_mode == "focus4":
            req_payload_type = dict(FOCUS4_OPTIONS).get(label, req_payload_type)
        elif self.layout_mode == "horizontal2":
            req_payload_type = dict(option for page in HORIZONTAL_PAGES for option in page).get(label, req_payload_type)
        self.record_usage(label)
        accepted, reason, req_obj = self._submit_to_iot(req_payload_type)
        self.pending_confirmation = None
        self.dwell_elapsed_s = 0.0
        self.hovered_label = None
        self._scan_elapsed_s = 0.0
        self._rearm_cooldown_remaining_s = 0.60
        if self.layout_mode in ("focus4", "horizontal2", "paginated9", "grid9"):
            self.buttons = self._rebuild_buttons()
        if accepted and req_obj is not None:
            self.active_request_id = str(req_obj["request_id"])
            self.active_request_type = str(req_obj["request_type"])
            self.active_request_status = str(req_obj["status"])
            self.active_request_timestamp = str(req_obj["timestamp_utc"])
            self.caregiver_feedback = (
                f"SENT {self.active_request_type} ({self.active_request_id} @ {self.active_request_timestamp}) — awaiting caregiver."
            )
            self._record_history(self.active_request_type, kind="quick_tile", status=self.active_request_status)
            self._speak_request(label, event_id=self.active_request_id)
        elif reason in ("duplicate_active_request", "duplicate_request_id"):
            self.caregiver_feedback = f"Duplicate prevented: '{label}' is already pending."
        elif reason == "dashboard_disconnected":
            if self._offline_request_queue:
                self.caregiver_feedback = (
                    f"DISCONNECTED — OFFLINE QUEUED ({len(self._offline_request_queue)}): '{label}' will sync on reconnect."
                )
            else:
                self.caregiver_feedback = f"DISCONNECTED: Unable to send '{label}' to caregiver dashboard."
        else:
            self.caregiver_feedback = f"Request notice ({reason}) for '{label}'."

    def step_cursor(
        self,
        cursor_xy: Optional[Tuple[float, float]],
        *,
        tracking_state: str,
        dt_s: float,
        is_diagnostic_mouse: bool = False,
        confidence: float = 1.0,
    ) -> None:
        """Advance dwell state safely with Rest Eyes pause, experimental grid9 guard, hysteresis & tracking-loss reset."""
        if (not is_diagnostic_mouse) and self.rest_eyes_mode:
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return
        if (not is_diagnostic_mouse) and self.layout_mode == "grid9" and (not self.experimental_grid9_calibrated):
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return
        if (not is_diagnostic_mouse) and (not self.allow_gaze_selection):
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return
        if tracking_state == "TRACKING_LOST" or cursor_xy is None:
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            self.gaze_confidence = 0.0
            self.tracking_available = False
            return
        self.tracking_available = True
        self.gaze_confidence = max(0.0, min(1.0, float(confidence)))
        if cursor_xy[0] < 0.0 or cursor_xy[0] > 1.0 or cursor_xy[1] < 0.0 or cursor_xy[1] > 1.0:
            # Looking off-screen immediately cancels active dwell accumulation
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return

        if tracking_state == "BLINK_HOLD":
            # Natural blink pauses dwell progression without triggering or wiping progress.
            return
        if (not is_diagnostic_mouse) and float(confidence) < self.min_gaze_confidence:
            # Block selection accumulation on low-confidence frames without advancing dwell.
            self.candidate_label = None
            return

        step_dt = max(0.0, float(dt_s))
        if self._rearm_cooldown_remaining_s > 0.0:
            self._rearm_cooldown_remaining_s = max(0.0, self._rearm_cooldown_remaining_s - step_dt)
            if self._rearm_cooldown_remaining_s > 0.0:
                return

        hit = next((b.label for b in self.buttons if b.contains(cursor_xy[0], cursor_xy[1])), None)
        if hit is None and self.hovered_label is not None:
            # Boundary hysteresis: retain current hover if cursor drifted within hysteresis_margin_norm.
            hovered_btn = next((b for b in self.buttons if b.label == self.hovered_label), None)
            if hovered_btn is not None and hovered_btn.contains(
                cursor_xy[0], cursor_xy[1], margin=self.hysteresis_margin_norm
            ):
                hit = self.hovered_label

        # Assisted candidate highlight: nearest tile within extended proximity margin (never forces dwell)
        self.candidate_label = hit
        if self.candidate_label is None and self.buttons:
            best_d = 1e9
            best_lbl: Optional[str] = None
            for b in self.buttons:
                if b.contains(cursor_xy[0], cursor_xy[1], margin=0.06):
                    cx_b = 0.5 * (b.x1 + b.x2)
                    cy_b = 0.5 * (b.y1 + b.y2)
                    dist = (cursor_xy[0] - cx_b) ** 2 + (cursor_xy[1] - cy_b) ** 2
                    if dist < best_d:
                        best_d = dist
                        best_lbl = b.label
            self.candidate_label = best_lbl

        if hit is None:
            self.hovered_label = None
            self.dwell_elapsed_s = 0.0
            if (
                self.layout_mode in ("horizontal2", "paginated9")
                and self.auto_scan_pages
                and self.pending_confirmation is None
            ):
                self._scan_elapsed_s += step_dt
                if self._scan_elapsed_s >= self.horizontal_scan_interval_s:
                    self.next_horizontal_page()
            return

        self._scan_elapsed_s = 0.0
        if hit != self.hovered_label:
            self.hovered_label = hit
            self.dwell_elapsed_s = 0.0
            return

        self.dwell_elapsed_s += step_dt
        if self.dwell_elapsed_s >= self.dwell_seconds:
            self.trigger_button(hit)

    def poll_caregiver_feedback(self, now_s: float, *, min_interval_s: float = 0.4) -> None:
        """Poll local store or HTTP dashboard for connection status and caregiver acknowledgements."""
        if (now_s - self._last_poll_s) < min_interval_s:
            return
        self._last_poll_s = now_s

        snap: Optional[Dict[str, Any]] = None
        if self.iot_store is not None:
            pre_snap = self.iot_store.snapshot(now_s=now_s)
            pre_seq = int(pre_snap.get("communication_mode", {}).get("rest_eyes_resume_seq", 0))
            if pre_seq > self._last_rest_resume_seq:
                self._last_rest_resume_seq = pre_seq
                if self.rest_eyes_mode:
                    self.exit_rest_eyes(trigger="non_gaze_caregiver", source="caregiver_dashboard")
            self.iot_store.update_communication_state(
                layout_mode=self.layout_mode,
                rest_eyes_mode=self.rest_eyes_mode,
                language=self.language,
                dwell_seconds=self.dwell_seconds,
            )
            snap = self.iot_store.snapshot(now_s=now_s)
        elif self.dashboard_url:
            try:
                hdrs = {"Authorization": f"Bearer {self.auth_token}"} if self.auth_token else {}
                req = Request(f"{self.dashboard_url}/api/state", headers=hdrs, method="GET")
                with urlopen(req, timeout=1.0) as resp:
                    snap = json.loads(resp.read().decode("utf-8"))
            except Exception:
                self.connection_status = "DISCONNECTED"
                return

        if snap is None:
            return

        comm_snap = snap.get("communication_mode", {})
        if isinstance(comm_snap, dict):
            r_seq = int(comm_snap.get("rest_eyes_resume_seq", 0))
            if r_seq > self._last_rest_resume_seq:
                self._last_rest_resume_seq = r_seq
                if self.rest_eyes_mode:
                    self.exit_rest_eyes(trigger="non_gaze_caregiver", source="caregiver_dashboard")

        sup_snap = snap.get("safety_supervisor", {})
        if isinstance(sup_snap, dict):
            self._remote_safety_locked = bool(sup_snap.get("mobility_locked", False))

        self.connection_status = str(snap["connection"]["status"])
        if self.dashboard_url and self._offline_request_queue:
            flushed: List[Dict[str, str]] = []
            hdrs = {"Content-Type": "application/json"}
            if self.auth_token:
                hdrs["Authorization"] = f"Bearer {self.auth_token}"
            for queued in self._offline_request_queue:
                q_req = Request(
                    f"{self.dashboard_url}/api/requests",
                    data=json.dumps(queued).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                try:
                    with urlopen(q_req, timeout=1.5) as q_resp:
                        q_body = json.loads(q_resp.read().decode("utf-8"))
                        req_d = q_body.get("request")
                        if req_d is not None:
                            self.active_request_id = str(req_d["request_id"])
                            self.active_request_type = str(req_d["request_type"])
                            self.active_request_status = str(req_d["status"])
                            self.caregiver_feedback = (
                                f"SYNCED OFFLINE '{self.active_request_type}' ({self.active_request_id})."
                            )
                        flushed.append(queued)
                except Exception:
                    break
            if flushed:
                self._offline_request_queue = [q for q in self._offline_request_queue if q not in flushed]

        latest_rep = snap.get("latest_caregiver_reply")
        spoke_reply_for_active = False
        if isinstance(latest_rep, dict) and latest_rep.get("reply_id"):
            rep_id = str(latest_rep["reply_id"])
            if rep_id != self._last_reply_id:
                self._last_reply_id = rep_id
                rep_msg = str(latest_rep.get("message", "")).strip()
                if rep_msg:
                    self.latest_reply_message = rep_msg
                    self.caregiver_feedback = f"CAREGIVER REPLY: {rep_msg}"
                    self._speak_caregiver_reply(rep_msg, event_id=rep_id)
                    if latest_rep.get("request_id") == self.active_request_id:
                        spoke_reply_for_active = True

        if self.active_request_id is not None:
            for req in snap.get("requests", []):
                if req.get("request_id") == self.active_request_id:
                    self.active_request_status = str(req.get("status", "PENDING"))
                    if self.active_request_status in ("ACKNOWLEDGED", "RESOLVED"):
                        ack_by = req.get("acknowledged_by") or "caregiver"
                        ack_ts = req.get("acknowledged_utc") or ""
                        if not self.latest_reply_message:
                            self.caregiver_feedback = (
                                f"{self.active_request_status}: {self.active_request_type} by {ack_by} @ {ack_ts}"
                            )
                        if self._last_ack_announced_id != self.active_request_id:
                            self._last_ack_announced_id = self.active_request_id
                            if not spoke_reply_for_active:
                                self._speak_caregiver_ack(
                                    self.active_request_type,
                                    event_id=f"ack_{self.active_request_id}",
                                )
                    break


def overlay_pip_preview(
    canvas: np.ndarray,
    camera_preview: Optional[np.ndarray],
    *,
    corner: str = "bottom_right",
    pip_width: int = 220,
    pip_height: int = 165,
) -> None:
    """Overlay optional small webcam PiP onto an existing UI canvas without allocating outside bounds."""
    if camera_preview is None or camera_preview.size == 0:
        return
    h, w = canvas.shape[:2]
    pw = min(max(120, int(pip_width)), max(120, w // 4))
    ph = min(max(90, int(pip_height)), max(90, h // 4))
    px = (w - pw - 16) if "right" in corner else 16
    py = (h - ph - 48) if "bottom" in corner else 48
    if px <= 16 or py <= 16 or px + pw >= w or py + ph >= h:
        return
    pv = cv2.resize(camera_preview, (pw, ph), interpolation=cv2.INTER_LINEAR)
    canvas[py : py + ph, px : px + pw] = pv
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (0, 225, 255), 2)
    cv2.putText(canvas, "PiP [I]", (px + 8, py + ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 240, 255), 1, cv2.LINE_AA)


def _theme_palette(theme: str, *, is_focus: bool) -> Dict[str, Tuple[int, int, int]]:
    t = str(theme).strip().lower()
    if t == "light":
        return {
            "bg": (240, 244, 248),
            "card": (255, 255, 255),
            "card_hover": (212, 236, 255),
            "card_cand": (235, 246, 255),
            "emerg": (215, 224, 252),
            "emerg_hover": (175, 194, 252),
            "cancel": (222, 226, 232),
            "cancel_hover": (198, 204, 214),
            "pending": (185, 242, 205),
            "border": (55, 85, 125),
            "border_hover": (0, 125, 215),
            "border_cand": (195, 130, 0),
            "border_emerg": (25, 35, 195),
            "border_pending": (20, 145, 60),
            "fg": (18, 24, 34),
            "sub_fg": (35, 68, 115),
            "hud_bg": (225, 232, 240),
            "hud_fg": (20, 28, 38),
            "ack_fg": (18, 125, 50),
            "pending_fg": (125, 80, 0),
        }
    if t == "high_contrast":
        return {
            "bg": (0, 0, 0),
            "card": (10, 14, 20),
            "card_hover": (0, 105, 175),
            "card_cand": (18, 36, 58),
            "emerg": (10, 16, 145),
            "emerg_hover": (20, 32, 205),
            "cancel": (38, 38, 44),
            "cancel_hover": (85, 85, 98),
            "pending": (15, 120, 52),
            "border": (255, 255, 0),
            "border_hover": (0, 255, 255),
            "border_cand": (0, 195, 255),
            "border_emerg": (255, 255, 255),
            "border_pending": (110, 255, 165),
            "fg": (255, 255, 255),
            "sub_fg": (225, 245, 180),
            "hud_bg": (0, 0, 0),
            "hud_fg": (245, 245, 245),
            "ack_fg": (115, 255, 155),
            "pending_fg": (255, 245, 130),
        }
    return {
        "bg": (6, 8, 12) if is_focus else (15, 19, 27),
        "card": (16, 26, 40) if is_focus else (32, 46, 68),
        "card_hover": (0, 115, 185) if is_focus else (44, 80, 125),
        "card_cand": (24, 48, 76),
        "emerg": (12, 18, 148),
        "emerg_hover": (25, 35, 205),
        "cancel": (45, 45, 52),
        "cancel_hover": (85, 85, 98),
        "pending": (18, 130, 60),
        "border": (230, 235, 245) if is_focus else (105, 135, 175),
        "border_hover": (0, 240, 255),
        "border_cand": (40, 190, 255),
        "border_emerg": (255, 255, 255) if is_focus else (110, 120, 255),
        "border_pending": (110, 255, 165),
        "fg": (255, 255, 255),
        "sub_fg": (195, 230, 250),
        "hud_bg": (14, 18, 26),
        "hud_fg": (215, 225, 235),
        "ack_fg": (120, 255, 160),
        "pending_fg": (240, 235, 150),
    }


def _fit_text_to_width(
    text: str,
    max_width_px: int,
    *,
    font_scale: float = 0.48,
    thickness: int = 1,
) -> str:
    """Truncate text cleanly with ellipsis so OpenCV putText never clips outside panel width."""
    s = str(text)
    if max_width_px <= 30 or not s:
        return s
    (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    if tw <= max_width_px:
        return s
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = s[:mid] + "..."
        (cw, _), _ = cv2.getTextSize(cand, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if cw <= max_width_px:
            lo = mid
        else:
            hi = mid - 1
    return (s[:lo] + "...") if lo > 0 else ""


def render_patient_communication_screen(
    ctrl: PatientCommunicationController,
    *,
    width: int = 1200,
    height: int = 900,
    cursor_xy: Optional[Tuple[float, float]] = None,
    raw_cursor_xy: Optional[Tuple[float, float]] = None,
    tracking_state: str = "ACTIVE",
    input_mode: str = "GAZE",
    eye_state_txt: str = "OPEN",
    viewport_transform: Optional[DisplayViewportTransform] = None,
    camera_preview: Optional[np.ndarray] = None,
    show_pip: Optional[bool] = None,
    top_inset_px: int = 0,
    warning_banner_text: Optional[str] = None,
) -> np.ndarray:
    """Render ARGUS Assist UI V2 communication screen with cached pictograms, themes, raw/assisted cursor, and PiP."""
    xform = viewport_transform or DisplayViewportTransform(width, height, width, height)
    is_focus = ctrl.layout_mode in ("focus4", "horizontal2")
    pal = _theme_palette(ctrl.theme, is_focus=is_focus)
    canvas = np.full((height, width, 3), pal["bg"], dtype=np.uint8)
    dwell_frac = (
        min(1.0, ctrl.dwell_elapsed_s / ctrl.dwell_seconds)
        if ctrl.hovered_label is not None and ctrl.dwell_seconds > 0
        else 0.0
    )
    cand_lbl = getattr(ctrl, "candidate_label", None)

    if ctrl.ui_page == "keyboard" and not is_focus:
        bx1, by1, bx2, by2 = xform.norm_rect_to_canvas_px(0.035, 0.145, 0.965, 0.212)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), pal["card"], -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), pal["border_hover"], 2)
        buf_txt = ctrl.composed_sentence if ctrl.composed_sentence else "<Dwell keys to compose sentence>"
        cv2.putText(canvas, f"Message: {buf_txt}_"[:72], (bx1 + 14, by1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72 * ctrl.font_scale, pal["fg"], 2, cv2.LINE_AA)

    for btn in ctrl.buttons:
        x1, y1, x2, y2 = xform.norm_rect_to_canvas_px(btn.x1, btn.y1, btn.x2, btn.y2)
        bw_px = max(20, x2 - x1)
        bh_px = max(20, y2 - y1)
        is_hover = ctrl.hovered_label == btn.label
        is_cand = (not is_hover) and (cand_lbl == btn.label)
        is_pending = (ctrl.pending_confirmation == btn.label) or (btn.request_type == "__CONFIRM_PENDING__")

        if is_pending:
            bg, border = pal["pending"], pal["border_pending"]
        elif btn.is_emergency:
            bg = pal["emerg_hover"] if is_hover else pal["emerg"]
            border = pal["border_hover"] if is_hover else (pal["border_cand"] if is_cand else pal["border_emerg"])
        elif btn.is_cancel:
            bg = pal["cancel_hover"] if is_hover else pal["cancel"]
            border = pal["border_hover"] if is_hover else (pal["border_cand"] if is_cand else pal["border"])
        else:
            bg = pal["card_hover"] if is_hover else (pal["card_cand"] if is_cand else pal["card"])
            border = pal["border_hover"] if is_hover else (pal["border_cand"] if is_cand else pal["border"])

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bg, -1)
        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            border,
            6 if (is_hover or is_pending) else (5 if is_cand else (4 if is_focus else 2)),
        )

        # Cached local PNG pictogram rendered cleanly in upper-middle region of focus / primary tiles
        asset_key = resolve_asset_key(btn.label, request_type=btn.request_type) if ctrl.ui_page != "keyboard" else None
        icon_drawn = False
        if asset_key is not None and bh_px >= 90 and bw_px >= 100:
            icon_sz = max(40, min(int(bw_px * 0.28), int(bh_px * (0.42 if is_focus else 0.38)), 176))
            icon_bgra = load_cached_pictogram_bgra(asset_key, icon_sz)
            if icon_bgra is not None:
                ix = x1 + (bw_px - icon_sz) // 2
                iy = y1 + max(16, int(bh_px * (0.11 if is_focus else 0.10)))
                composite_bgra(canvas, icon_bgra, (ix, iy))
                icon_drawn = True

        shown_text = ctrl.display_label(btn.label)
        disp_label = f"CONFIRM: {shown_text}" if (ctrl.pending_confirmation == btn.label) else shown_text
        if is_focus:
            base_scale = max(0.85, min(1.85, (width / 820.0) * (0.95 if ctrl.layout_mode == "horizontal2" else 0.88)))
        else:
            base_scale = max(0.58, min(1.02, width / 1350.0)) * (0.85 if ctrl.ui_page == "keyboard" else 1.0)
        font_scale = max(0.55, min(2.0, base_scale * ctrl.font_scale))
        (tw, th), _ = cv2.getTextSize(disp_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 3 if is_focus else 2)
        tx = x1 + max(8, (bw_px - tw) // 2)
        ty = (
            y1 + int(bh_px * (0.69 if is_focus else 0.67)) + th // 2
            if icon_drawn
            else y1 + (bh_px + th) // 2 - (16 if is_focus else 0)
        )
        cv2.putText(canvas, disp_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, pal["fg"], 3 if is_focus else 2, cv2.LINE_AA)

        # Bilingual Hindi Devanagari (cached strip when TTF available) + ASCII fallback subtitle
        dev_key = ctrl.pending_confirmation if (btn.request_type == "__CONFIRM_PENDING__" and ctrl.pending_confirmation) else btn.label
        dev_txt = PATIENT_LABEL_DEVANAGARI.get(dev_key, "")
        sub_lbl = FOCUS4_BILINGUAL_SUB.get(btn.label, "")
        if not sub_lbl and btn.request_type == "__CONFIRM_PENDING__" and ctrl.pending_confirmation:
            sub_lbl = f"Send {ctrl.pending_confirmation} / Bhejein"
        if is_focus or icon_drawn:
            dev_strip = render_cached_hindi_strip(dev_txt, max(20, int(round(28 * font_scale))), pal["sub_fg"]) if dev_txt else None
            if dev_strip is not None:
                sx = x1 + max(8, (bw_px - dev_strip.shape[1]) // 2)
                sy = min(y2 - dev_strip.shape[0] - 24, ty + 10)
                composite_bgra(canvas, dev_strip, (sx, sy))
            elif sub_lbl:
                sub_scale = max(0.52, font_scale * 0.48)
                (sw, sh), _ = cv2.getTextSize(sub_lbl, cv2.FONT_HERSHEY_SIMPLEX, sub_scale, 1)
                cv2.putText(canvas, sub_lbl, (x1 + max(8, (bw_px - sw) // 2), min(y2 - 26, ty + sh + 18)), cv2.FONT_HERSHEY_SIMPLEX, sub_scale, pal["sub_fg"], 2, cv2.LINE_AA)

        # Shortcut digit hint for primary quick grid
        if btn.index < 9 and ctrl.ui_page != "keyboard":
            cv2.putText(canvas, f"[{btn.index + 1}]", (x1 + 14, y1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58 if is_focus else 0.52, pal["sub_fg"], 1, cv2.LINE_AA)

        # Assisted candidate badge + visible dwell progress bar along bottom edge
        if is_cand:
            cv2.putText(canvas, "CANDIDATE", (max(x1 + 10, x2 - 110), y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, pal["border_cand"], 1, cv2.LINE_AA)
        if is_hover and dwell_frac > 0.0:
            bar_w = int(round((bw_px - 16) * dwell_frac))
            cv2.rectangle(canvas, (x1 + 8, y2 - 26), (x2 - 8, y2 - 6), (22, 32, 46), -1)
            cv2.rectangle(canvas, (x1 + 8, y2 - 26), (x1 + 8 + max(4, bar_w), y2 - 6), (0, 235, 255), -1)
            pct_s = f"HOLD {int(round(dwell_frac * 100.0))}%"
            cv2.putText(canvas, pct_s, (x1 + 14, y2 - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 240, 255), 2, cv2.LINE_AA)

    # Raw gaze diamond indicator (visually distinct from smoothed cursor)
    if raw_cursor_xy is not None:
        rx, ry = xform.norm_to_canvas_px(raw_cursor_xy[0], raw_cursor_xy[1])
        cv2.drawMarker(canvas, (rx, ry), (0, 155, 255), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)

    if cursor_xy is not None:
        cx, cy = xform.norm_to_canvas_px(cursor_xy[0], cursor_xy[1])
        c_col = (0, 255, 180) if tracking_state == "ACTIVE" else (0, 175, 255)
        cv2.circle(canvas, (cx, cy), 19, c_col, 3, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 5, (0, 255, 255), -1, cv2.LINE_AA)
        if dwell_frac > 0.0:
            cv2.ellipse(canvas, (cx, cy), (28, 28), -90, 0, int(round(360 * dwell_frac)), (0, 225, 255), 5, cv2.LINE_AA)

    pip_enabled = bool(ctrl.show_pip) if show_pip is None else bool(show_pip)
    if pip_enabled and camera_preview is not None:
        overlay_pip_preview(canvas, camera_preview, corner="bottom_right")

    if getattr(ctrl, "rest_eyes_mode", False):
        ov = canvas.copy()
        cv2.rectangle(ov, (0, 0), (width, height), (8, 14, 24), -1)
        cv2.addWeighted(ov, 0.86, canvas, 0.14, 0.0, canvas)
        r_title = "REST EYES MODE (GAZE PAUSED)"
        r_sub = "Gaze paused. Press [Z], Space, or Caregiver Resume."
        t_scale = max(0.70, min(1.05, width / 960.0))
        s_scale = max(0.48, min(0.68, width / 1450.0))
        (tw1, _), _ = cv2.getTextSize(r_title, cv2.FONT_HERSHEY_SIMPLEX, t_scale, 3)
        (tw2, _), _ = cv2.getTextSize(r_sub, cv2.FONT_HERSHEY_SIMPLEX, s_scale, 2)
        cv2.putText(
            canvas,
            r_title,
            (max(16, (width - tw1) // 2), max(120, height // 2 - 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            t_scale,
            (130, 235, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            r_sub,
            (max(16, (width - tw2) // 2), max(168, height // 2 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            s_scale,
            (225, 235, 245),
            2,
            cv2.LINE_AA,
        )

    # Non-overlapping Band 2 alert strip placed cleanly below top HUD bar and above tiles (y < 0.145)
    alert_y1 = (top_inset_px + 32) if top_inset_px > 0 else max(34, int(round(height * 0.045)))
    active_warn_msg: Optional[str] = None
    active_warn_bg = (20, 48, 155)
    if warning_banner_text:
        active_warn_msg = str(warning_banner_text)
        active_warn_bg = (20, 40, 175)
    elif (not getattr(ctrl, "rest_eyes_mode", False)) and input_mode != "MOUSE" and tracking_state == "TRACKING_LOST":
        active_warn_msg = "EYE TRACKING LOST - Center face in camera or press [M] Mouse (Dwell paused)"
        active_warn_bg = (20, 58, 145)
    elif ctrl.layout_mode == "grid9" and not getattr(ctrl, "experimental_grid9_calibrated", False):
        active_warn_msg = "GRID9 LOCKED FOR GAZE: requires >=9pt continuous calibration [C]"
        active_warn_bg = (30, 35, 160)

    if active_warn_msg and not getattr(ctrl, "rest_eyes_mode", False):
        w_scale = max(0.42, min(0.54, width / 1950.0))
        fit_warn = _fit_text_to_width(active_warn_msg, width - 52, font_scale=w_scale, thickness=1)
        cv2.rectangle(canvas, (14, alert_y1), (width - 14, alert_y1 + 28), active_warn_bg, -1)
        cv2.rectangle(canvas, (14, alert_y1), (width - 14, alert_y1 + 28), (0, 200, 255), 1)
        cv2.putText(canvas, fit_warn, (24, alert_y1 + 19), cv2.FONT_HERSHEY_SIMPLEX, w_scale, (255, 245, 200), 1, cv2.LINE_AA)

    ack_col = pal["ack_fg"] if ctrl.active_request_status in ("ACKNOWLEDGED", "RESOLVED") else pal["pending_fg"]
    conf_pct = int(round(max(0.0, min(1.0, float(getattr(ctrl, "gaze_confidence", 1.0)))) * 100.0))
    if getattr(ctrl, "latest_reply_message", None) and not getattr(ctrl, "rest_eyes_mode", False):
        toast_y1 = int(height * 0.892)
        toast_txt = _fit_text_to_width(f"CAREGIVER REPLY: {ctrl.latest_reply_message}", width - 52, font_scale=0.50, thickness=2)
        cv2.rectangle(canvas, (16, toast_y1), (width - 16, toast_y1 + 28), (20, 92, 58), -1)
        cv2.rectangle(canvas, (16, toast_y1), (width - 16, toast_y1 + 28), (110, 245, 165), 2)
        cv2.putText(canvas, toast_txt, (24, toast_y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

    reply_banner = f" | Reply: {ctrl.latest_reply_message}" if getattr(ctrl, "latest_reply_message", None) else ""
    if ctrl.layout_mode == "focus4":
        top_txt = _fit_text_to_width(
            f"FOCUS_4 | {input_mode} | Track: {tracking_state} ({conf_pct}%) | Cal: {ctrl.calibration_quality} | Dwell: {ctrl.dwell_seconds:.1f}s | {ctrl.caregiver_feedback}",
            width - 24,
            font_scale=0.45,
        )
        bot_txt = _fit_text_to_width(
            f"Req: {ctrl.active_request_type or 'None'} [{ctrl.active_request_status}] | [L] Layout | [C] Calib | [M] Mouse | [D] Dwell | [Z] Rest | [Q] Exit",
            width - 24,
            font_scale=0.44,
        )
        cv2.rectangle(canvas, (0, 0), (width, max(28, int(height * 0.04))), pal["hud_bg"], -1)
        cv2.putText(canvas, top_txt, (12, max(20, int(height * 0.028))), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ack_col, 1, cv2.LINE_AA)
        y_bot = int(height * 0.955)
        cv2.rectangle(canvas, (0, y_bot), (width, height), pal["hud_bg"], -1)
        cv2.putText(canvas, bot_txt, (12, min(height - 8, y_bot + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, pal["hud_fg"], 1, cv2.LINE_AA)
        return canvas
    if ctrl.layout_mode == "horizontal2":
        pg_num = (ctrl.horizontal_page_index % len(HORIZONTAL_PAGES)) + 1
        scan_s = (
            f"AUTO-SCAN {max(0.0, ctrl.horizontal_scan_interval_s - ctrl._scan_elapsed_s):.1f}s"
            if ctrl.auto_scan_pages
            else "SCAN PAUSED"
        )
        line_h = _fit_text_to_width(
            f"HORIZONTAL_2 Page {pg_num}/{len(HORIZONTAL_PAGES)} | {scan_s} (gaze center gap) | {input_mode} | {conf_pct}% | Dwell: {ctrl.dwell_seconds:.1f}s | {ctrl.caregiver_feedback}",
            width - 28,
            font_scale=0.46,
        )
        foot_h = _fit_text_to_width("[N] Next | [P] Scan | [D] Dwell | [L] Layout | [C] Calib | [M] Mouse | [Q] Exit", width - 28, font_scale=0.46)
        if top_inset_px > 0:
            cv2.rectangle(canvas, (0, top_inset_px), (width, top_inset_px + 30), pal["hud_bg"], -1)
            cv2.putText(canvas, line_h, (14, top_inset_px + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ack_col, 1, cv2.LINE_AA)
            draw_hud_panels(canvas, header_lines=[], footer_lines=[(foot_h, pal["hud_fg"])])
        else:
            draw_hud_panels(canvas, header_lines=[(line_h, ack_col)], footer_lines=[(foot_h, pal["hud_fg"])], badge_text=f"PG {pg_num}/{len(HORIZONTAL_PAGES)}", badge_color=(25, 110, 165))
        return canvas
    if ctrl.layout_mode == "paginated9":
        pg_num = (ctrl.horizontal_page_index % len(PAGINATED9_PAGES)) + 1
        l1 = _fit_text_to_width(
            f"PAGINATED_9 Pg {pg_num}/{len(PAGINATED9_PAGES)} | {input_mode} | Track: {tracking_state} ({conf_pct}%) | Cal: {ctrl.calibration_quality} | Dwell: {ctrl.dwell_seconds:.1f}s | Req: {ctrl.active_request_type or 'None'} [{ctrl.active_request_status}]",
            width - 28,
            font_scale=0.45,
        )
        foot_p9 = _fit_text_to_width("[N] Next Page | [Z] Rest Eyes | [D] Dwell (1.0/1.5/2.5s) | [L] Layout | [T] Theme | [I] PiP | [C] Calib | [M] Mouse | [Q] Exit", width - 28, font_scale=0.44)
        if top_inset_px > 0:
            cv2.rectangle(canvas, (0, top_inset_px), (width, top_inset_px + 30), pal["hud_bg"], -1)
            cv2.putText(canvas, l1, (14, top_inset_px + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ack_col, 1, cv2.LINE_AA)
            draw_hud_panels(canvas, header_lines=[], footer_lines=[(foot_p9, pal["hud_fg"])])
        else:
            header = [
                (l1, (235, 245, 255)),
                (_fit_text_to_width(f"Status: {ctrl.caregiver_feedback}{reply_banner}", width - 160, font_scale=0.48), ack_col),
            ]
            draw_hud_panels(canvas, header_lines=header, footer_lines=[(foot_p9, pal["hud_fg"])], badge_text=f"P9:{pg_num}/{len(PAGINATED9_PAGES)}", badge_color=(30, 125, 160))
        return canvas

    key_range = "1-4" if ctrl.simple_mode else "1-9"
    foot_def = _fit_text_to_width(f"Keys: [{key_range}] Select | [Enter] Confirm | [Esc] Cancel | [Z] Rest | [D] Dwell | [L] Layout | [T] Theme | [Q] Exit", width - 28, font_scale=0.45)
    if top_inset_px > 0:
        sub_l = _fit_text_to_width(
            f"ARGUS Assist ({ctrl.layout_mode.upper()}) | {ctrl.language.upper()} | Track: {tracking_state} ({conf_pct}%) | IoT: {ctrl.connection_status} | {ctrl.caregiver_feedback}",
            width - 28,
            font_scale=0.45,
        )
        cv2.rectangle(canvas, (0, top_inset_px), (width, top_inset_px + 30), pal["hud_bg"], -1)
        cv2.putText(canvas, sub_l, (14, top_inset_px + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ack_col, 1, cv2.LINE_AA)
        draw_hud_panels(canvas, header_lines=[], footer_lines=[(foot_def, (215, 215, 215))])
    else:
        header = [
            (_fit_text_to_width(f"ARGUS Assist ({ctrl.layout_mode.upper()} / {ctrl.ui_page.upper()}) | Lang: {ctrl.language.upper()} | Theme: {ctrl.theme} | Input: {input_mode} | Track: {tracking_state} ({conf_pct}%) | Dwell: {ctrl.dwell_seconds:.1f}s", width - 180), (240, 240, 240)),
            (_fit_text_to_width(f"IoT: {ctrl.connection_status} | Active Req: {ctrl.active_request_type or 'None'} [{ctrl.active_request_status}] | Eye: {eye_state_txt} | Physical Motor: STOP (DISABLED)", width - 180), (160, 235, 255)),
            (_fit_text_to_width(f"Status: {ctrl.caregiver_feedback}{reply_banner}", width - 40), ack_col),
        ]
        badge_txt = f"IOT:{ctrl.connection_status}"
        badge_col = (35, 145, 70) if ctrl.connection_status == "CONNECTED" else (140, 90, 30)
        draw_hud_panels(canvas, header_lines=header, footer_lines=[(foot_def, (215, 215, 215))], badge_text=badge_txt, badge_color=badge_col)
    return canvas


def render_calibration_target_overlay(
    canvas: np.ndarray,
    *,
    label: str,
    target_xy: Tuple[float, float],
    status_msg: str,
    xform: Optional[DisplayViewportTransform] = None,
    progress_frac: Optional[float] = None,
    settling: bool = False,
    samples_collected: int = 0,
    samples_required: int = 8,
    lighting_txt: str = "OK",
    tracking_quality_txt: str = "READY",
    head_pose_txt: str = "CENTERED",
    phase_s: float = 0.0,
) -> None:
    """Fullscreen calibration wizard overlay with animated bullseye, lighting/head guidance & capture arc."""
    h, w = canvas.shape[:2]
    vp = xform or DisplayViewportTransform(w, h, w, h)
    ov = canvas.copy()
    cv2.rectangle(ov, (0, 0), (w, h), (8, 12, 18), -1)
    cv2.addWeighted(ov, 0.90, canvas, 0.10, 0.0, canvas)

    # Top guidance HUD bar
    cv2.rectangle(canvas, (0, 0), (w, 56), (14, 22, 34), -1)
    cv2.line(canvas, (0, 56), (w, 56), (0, 180, 240), 2)
    hud_top = _fit_text_to_width(
        f"FULLSCREEN CALIBRATION WIZARD | {label} | Face/Eye: {tracking_quality_txt} | Light: {lighting_txt} | Head: {head_pose_txt}",
        w - 32,
        font_scale=0.52,
    )
    cv2.putText(canvas, hud_top, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 245, 255), 1, cv2.LINE_AA)

    px_t, py_t = vp.norm_to_canvas_px(target_xy[0], target_xy[1])
    ring_col = (0, 210, 255) if settling else (65, 245, 120)
    pulse_r = int(round(42 + 6 * math.sin(phase_s * 6.0)))
    cv2.line(canvas, (px_t - 54, py_t), (px_t + 54, py_t), (75, 95, 115), 1, cv2.LINE_AA)
    cv2.line(canvas, (px_t, py_t - 54), (px_t, py_t + 54), (75, 95, 115), 1, cv2.LINE_AA)
    cv2.circle(canvas, (px_t, py_t), pulse_r, ring_col, 2, cv2.LINE_AA)
    cv2.circle(canvas, (px_t, py_t), 34, ring_col, 3, cv2.LINE_AA)
    frac = progress_frac if progress_frac is not None else (samples_collected / float(max(1, samples_required)))
    if frac > 0.0:
        cv2.ellipse(
            canvas,
            (px_t, py_t),
            (40, 40),
            -90,
            0,
            int(round(360.0 * max(0.0, min(1.0, frac)))),
            (80, 255, 150),
            6,
            cv2.LINE_AA,
        )
    cv2.circle(canvas, (px_t, py_t), 12, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px_t, py_t), 4, (255, 255, 255), -1, cv2.LINE_AA)

    phase_tag = "SETTLE EYES..." if settling else f"CAPTURING ({samples_collected}/{samples_required})"
    cv2.putText(canvas, phase_tag, (max(16, min(w - 240, px_t - 78)), max(86, py_t - 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ring_col, 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, h - 54), (w, h), (14, 22, 34), -1)
    bot_msg = _fit_text_to_width(f"{status_msg} | [Esc] Cancel Wizard", w - 32, font_scale=0.54)
    cv2.putText(canvas, bot_msg, (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 245, 255), 1, cv2.LINE_AA)


def render_calibration_summary_overlay(
    canvas: np.ndarray,
    summary: Dict[str, Any],
) -> None:
    """Render post-calibration review panel with region errors, layout approvals & targeted recalibration actions."""
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, h), (12, 18, 28), -1)
    pad_x = max(24, int(w * 0.05))
    cv2.putText(canvas, "ARGUS EYE CALIBRATION SUMMARY", (pad_x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 230, 255), 2, cv2.LINE_AA)
    verdict = str(summary.get("verdict_title", "Calibration Reviewed"))
    verdict_col = tuple(summary.get("verdict_color", (110, 245, 155)))
    cv2.putText(canvas, _fit_text_to_width(verdict, w - 2 * pad_x, font_scale=0.68, thickness=2), (pad_x, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.68, verdict_col, 2, cv2.LINE_AA)

    lines = [
        f"RMSE (Combined / Horiz / Vert): {summary.get('rmse_norm', 0.0):.3f} / {summary.get('h_rmse', 0.0):.3f} / {summary.get('v_rmse', 0.0):.3f} (target <= 0.070)",
        f"Accuracy -> 4-Quadrant: {summary.get('quad_acc', 0.0):.0%} | Horizontal-Only: {summary.get('horiz_acc', 0.0):.0%} | Paginated-9: {summary.get('paginated9_acc', 0.0):.0%}",
        f"Approved Layouts -> PAGINATED_9: {summary.get('paginated9_ok')} | FOCUS_4: {summary.get('focus4_ok')} | HORIZONTAL_2: {summary.get('horizontal2_ok')}",
        f"Recommended Layout: {str(summary.get('recommended_layout', 'horizontal2')).upper()} | Weak Regions: {', '.join(summary.get('weak_regions', [])) or 'None'}",
        f"Reason: {summary.get('explanation', '')}",
    ]
    y = 132
    for ln in lines:
        cv2.putText(canvas, _fit_text_to_width(ln, w - 2 * pad_x, font_scale=0.52), (pad_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (225, 235, 245), 1, cv2.LINE_AA)
        y += 34

    # Draw 2x2 Quadrant Heatmap Cards
    per_reg = dict(summary.get("per_region_error") or {})
    weak_set = set(summary.get("weak_regions") or [])
    gx0, gy0 = pad_x, y + 10
    qw, qh = max(140, (w - 2 * pad_x - 24) // 2), max(72, int(h * 0.14))
    quad_layout = [("TOP_LEFT", 0, 0), ("TOP_RIGHT", 1, 0), ("BOTTOM_LEFT", 0, 1), ("BOTTOM_RIGHT", 1, 1)]
    for reg, c, r in quad_layout:
        err = float(per_reg.get(reg, 0.0))
        is_w = reg in weak_set
        bg = (25, 40, 130) if is_w else ((20, 88, 95) if err > 0.070 else (22, 95, 52))
        x1 = gx0 + c * (qw + 24)
        y1 = gy0 + r * (qh + 14)
        cv2.rectangle(canvas, (x1, y1), (x1 + qw, y1 + qh), bg, -1)
        cv2.rectangle(canvas, (x1, y1), (x1 + qw, y1 + qh), (210, 230, 245), 2)
        tag = f"{reg}: RMSE={err:.3f} {'(WEAK)' if is_w else '(OK)'}"
        cv2.putText(canvas, tag, (x1 + 14, y1 + qh // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, h - 64), (w, h), (18, 28, 44), -1)
    actions = "[Enter / Space] Apply Recommended | [T] Targeted Weak-Region Recalib | [H] Horiz-Only 3-Pt | [C] Full Recalib | [M] Mouse"
    cv2.putText(canvas, _fit_text_to_width(actions, w - 32, font_scale=0.50), (16, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 245, 195), 2, cv2.LINE_AA)
