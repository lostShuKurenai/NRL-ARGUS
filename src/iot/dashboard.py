"""Mobile-first ARGUS Care caregiver web application & optional authenticated LAN server."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from src.iot.lan_security import LANSafetyAuth, build_optional_ssl_context
from src.iot.protocol import CAREGIVER_REPLY_PRESETS, LocalIoTStateStore, SUPPORTED_CAREGIVER_REQUESTS
from src.reach.events import SafetyEventType
from src.reach.mqtt_transport import find_forbidden_keys_recursive

MANIFEST_JSON = json.dumps(
    {
        "name": "ARGUS Care — Caregiver Assistive Monitor",
        "short_name": "ARGUS Care",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0f172a",
        "theme_color": "#0284c7",
        "description": "Local assistive caregiver alerts (no remote motors, no biometrics).",
    },
    indent=2,
)

SERVICE_WORKER_JS = """// ARGUS Care minimal offline shell service worker (foreground polling only; NO OS background push).
self.addEventListener("install", (event) => { self.skipWaiting(); });
self.addEventListener("activate", (event) => { event.waitUntil(self.clients.claim()); });
self.addEventListener("fetch", (event) => { /* Network-first live telemetry */ });
"""

LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ARGUS Care — Caregiver Sign-In</title>
  <style>
    body { margin:0; padding:24px; background:#0f172a; color:#f1f5f9; font-family:system-ui, sans-serif; display:flex; justify-content:center; align-items:center; min-height:100vh; }
    .box { width:100%; max-width:380px; background:#1e293b; padding:24px; border-radius:14px; border:1px solid #334155; }
    input, button { width:100%; padding:12px; margin-top:12px; border-radius:8px; font-size:1rem; box-sizing:border-box; }
    input { background:#0f172a; border:1px solid #475569; color:#fff; }
    button { background:#0284c7; border:none; color:#fff; font-weight:700; cursor:pointer; }
    .err { color:#fca5a5; margin-top:8px; font-size:0.9rem; }
  </style>
</head>
<body>
  <div class="box">
    <h2>ARGUS Care Sign-In</h2>
    <p style="color:#94a3b8;font-size:0.9rem;">Enter the session token provided privately by the operator.</p>
    <input id="tok" type="password" placeholder="Caregiver access token" autocomplete="off" />
    <button onclick="doLogin()">Unlock ARGUS Care / लॉगिन करें</button>
    <div id="err" class="err"></div>
  </div>
  <script>
    async function doLogin() {
      const r = await fetch("/login", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({token:document.getElementById("tok").value})});
      if (r.ok) { location.href = "/"; } else { document.getElementById("err").textContent = "Invalid token / अमान्य टोकन"; }
    }
  </script>
</body>
</html>
"""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <title>ARGUS Care — Caregiver Monitor</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --text:#f1f5f9; --muted:#94a3b8; --ok:#22c55e; --warn:#f59e0b; --danger:#ef4444; --accent:#38bdf8; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin:0; padding:12px; background:var(--bg); color:var(--text); max-width:960px; margin-inline:auto; }
    header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:14px; padding:14px; background:var(--card); border-radius:12px; border:1px solid #334155; }
    .badge { padding:7px 12px; border-radius:999px; font-weight:700; font-size:0.85rem; display:inline-block; }
    .ok { background:#14532d; color:#86efac; }
    .bad { background:#7f1d1d; color:#fca5a5; }
    .warn { background:#78350f; color:#fde68a; }
    .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:14px; }
    .card { background:var(--card); padding:12px; border-radius:10px; border:1px solid #334155; }
    .label { color:var(--muted); font-size:0.74rem; text-transform:uppercase; letter-spacing:0.04em; }
    .val { font-size:1.05rem; font-weight:700; margin-top:4px; color:#fff; word-break:break-word; }
    .panel { background:var(--card); padding:14px; border-radius:12px; border:1px solid #334155; margin-bottom:14px; }
    .pending-box { background:#451a03; border:2px solid #f59e0b; padding:14px; border-radius:12px; margin-bottom:14px; }
    .urgent-box { background:#450a0a; border:2px solid #ef4444; padding:14px; border-radius:12px; margin-bottom:14px; }
    .disclaimer { background:#1e293b; border-left:4px solid #38bdf8; padding:10px 12px; border-radius:8px; margin-bottom:12px; font-size:0.84rem; color:#cbd5e1; }
    .btn-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
    button { cursor:pointer; border:none; border-radius:10px; padding:12px 14px; font-weight:700; font-size:0.95rem; background:#0284c7; color:#fff; min-height:44px; }
    button.emerg { background:#dc2626; }
    button.ack { background:#16a34a; width:100%; margin-top:8px; font-size:1rem; }
    button.resolve { background:#0284c7; width:100%; margin-top:6px; font-size:0.95rem; }
    .req-card { background:#0f172a; padding:12px; border-radius:10px; border:1px solid #334155; margin-top:8px; }
    .notice { font-size:0.82rem; color:var(--muted); margin-top:4px; }
  </style>
</head>
<body>
  <header>
    <div>
      <strong style="font-size:1.15rem;">ARGUS Care V3</strong>
      <div class="notice">Patient Care &amp; Safety Monitor · No remote motors · Foreground alerts only</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <select id="alertPrefSel" onchange="saveAlertPref()" style="background:#334155;color:#fff;border:none;border-radius:8px;padding:8px 10px;font-size:0.82rem;">
        <option value="OFF">Sound: OFF</option>
        <option value="EMERGENCY_ONLY">Alert: Emergency Only</option>
        <option value="ALL">Sound: All Requests</option>
      </select>
      <span id="supBadge" class="badge ok">SAFETY: NORMAL</span>
      <span id="connBadge" class="badge bad">OFFLINE / ऑफ़लाइन</span>
    </div>
  </header>

  <div class="disclaimer" id="disclaimerBox">
    SAFETY NOTICE (NOT MEDICAL ADVICE): ARGUS Watch / Care provides assistive monitoring cues only. It does not diagnose seizures, unconsciousness, or medical emergencies. Always verify patient safety in person.
  </div>

  <section class="panel" id="latestReqSection">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>Latest Patient Request &amp; Quick Reply / नवीनतम अनुरोध व उत्तर</strong>
      <span id="commModeBadge" class="badge ok">MODE: focus4</span>
    </div>
    <div id="latestReqCard" class="notice" style="margin-top:8px;">No requests received yet.</div>
    <div class="btn-row" id="quickReplyRow" style="margin-top:8px;"></div>
    <div style="display:flex;gap:8px;margin-top:8px;">
      <input id="customReplyInput" placeholder="Custom caregiver reply (e.g. Bringing water now)..." style="flex:1;padding:8px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;" />
      <button onclick="sendQuickReply(document.getElementById('customReplyInput').value)" style="padding:8px 14px;">Send Reply</button>
    </div>
  </section>

  <section id="urgentSafetySection" class="urgent-box" style="display:none;">
    <strong style="font-size:1.08rem;">URGENT SAFETY ALERTS / आपातकालीन सुरक्षा चेतावनी</strong>
    <div class="notice" id="mobLockBanner" style="color:#fecaca;">Mobility Status: CHECKING...</div>
    <div id="urgentSafetyList"></div>
  </section>

  <section id="pendingSection" class="pending-box" style="display:none;">
    <strong style="font-size:1.05rem;">Routine Care Requests / सामान्य अनुरोध</strong>
    <div id="pendingList"></div>
  </section>

  <section class="panel" id="mobilityPanel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>Live Mobility &amp; Hand Telemetry (Read-Only)</strong>
      <span id="telemFreshBadge" class="badge bad">STALE</span>
    </div>
    <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-top:10px;">
      <div id="dirArrowBox" style="width:76px;height:76px;border-radius:14px;background:#0f172a;border:2px solid #334155;display:flex;flex-direction:column;align-items:center;justify-content:center;font-weight:800;">
        <span id="dirArrow" style="font-size:1.9rem;line-height:1;">■</span>
        <span id="dirLabel" style="font-size:0.7rem;color:#94a3b8;margin-top:4px;">STOP</span>
      </div>
      <div style="flex:1;min-width:220px;font-size:0.9rem;line-height:1.5;">
        <div><strong>Predicted Gesture:</strong> <span id="predGestVal">-</span> | <strong>Stable:</strong> <span id="stableGestVal">-</span> (<span id="confVal">0%</span>)</div>
        <div><strong>Proposed Cmd:</strong> <span id="propCmdVal">STOP</span> | <strong>Accepted Sim Cmd:</strong> <span id="accSimVal">STOP</span></div>
        <div><strong>Armed:</strong> <span id="armedVal">NO</span> | <strong>E-STOP:</strong> <span id="estopVal">NO</span> | <strong>Physical Motor:</strong> <span id="physMotVal">STOP</span></div>
        <div class="notice"><strong>Model:</strong> <span id="handModelVal">-</span> · <strong>Reject:</strong> <span id="rejVal">-</span> · <strong>Updated:</strong> <span id="telemTsVal">-</span></div>
      </div>
    </div>
  </section>

  <section class="grid">
    <div class="card"><div class="label">App Mode / मोड</div><div class="val" id="modeVal">COMMUNICATION</div></div>
    <div class="card"><div class="label">Tracking / ट्रैकिंग</div><div class="val" id="trackVal">UNAVAILABLE</div></div>
    <div class="card"><div class="label">Calib & Models</div><div class="val" id="modelVal">-</div></div>
    <div class="card"><div class="label">Hand Gesture</div><div class="val" id="handVal">-</div></div>
    <div class="card"><div class="label">Eye / Gaze</div><div class="val" id="gazeVal">-</div></div>
    <div class="card"><div class="label">Sim Wheelchair</div><div class="val" id="simVal">-</div></div>
    <div class="card"><div class="label">Safety Supervisor</div><div class="val" id="supStateVal">NORMAL</div></div>
    <div class="card"><div class="label">Mobility Lock</div><div class="val" id="mobLockVal">UNLOCKED (DISARMED)</div></div>
    <div class="card"><div class="label">Physical Motor</div><div class="val" id="motorVal">STOP (DISABLED)</div></div>
    <div class="card"><div class="label">Camera Health</div><div class="val" id="camHealthVal">UNKNOWN</div></div>
    <div class="card"><div class="label">Companion Status</div><div class="val" id="companionVal">IDLE</div></div>
    <div class="card"><div class="label">FPS / Requests</div><div class="val" id="perfVal">-</div></div>
  </section>

  <section class="panel" id="watchPanel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>ARGUS Watch Status (Experimental · Event-Only · No Raw Video on Phone)</strong>
      <span id="watchOriginBadge" class="badge warn">SIMULATED</span>
    </div>
    <div class="notice" id="watchSummaryLine" style="margin-top:6px;">Watch initializing...</div>
  </section>

  <section class="panel" id="reminderPanel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>Companion &amp; Reminder Settings (Schedule Cues Only — No Dosage Advice)</strong>
      <span class="notice" id="reminderCountBadge">0 active</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;">
      <input id="remTitleInput" placeholder="Reminder label (e.g. Water check-in, Medicine reminder)" style="flex:1;min-width:180px;padding:8px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;" />
      <input id="remIntervalInput" type="number" min="5" max="720" value="60" style="width:96px;padding:8px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;" />
      <button onclick="addReminder()" style="padding:8px 14px;">Add Reminder</button>
    </div>
    <div id="reminderList" class="notice" style="margin-top:8px;">No reminders configured.</div>
  </section>

  <section class="panel" id="demoControls">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>Simulated Patient &amp; Safety Tests (Synthetic / Experimental)</strong>
      <button onclick="resumeRestEyes()" style="background:#475569;padding:8px 12px;font-size:0.84rem;">Caregiver Resume Rest Eyes</button>
    </div>
    <div class="btn-row" id="simButtons"></div>
    <div class="btn-row" id="simSafetyButtons"></div>
    <div class="notice" id="simStatus"></div>
  </section>

  <section class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>Request History &amp; Analytics / अनुरोध इतिहास</strong>
      <a href="/api/requests.csv" download="argus_care_requests.csv" style="color:#38bdf8;font-size:0.86rem;font-weight:700;text-decoration:none;">Export CSV</a>
    </div>
    <div class="notice" id="analyticsLine">Mean response: -</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;">
      <input id="reqFilterQ" placeholder="Search requests..." oninput="refresh()" style="flex:1;min-width:140px;padding:8px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;" />
      <input id="reqFilterDate" type="date" onchange="refresh()" style="padding:8px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;" />
      <select id="reqFilterStatus" onchange="refresh()" style="padding:8px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff;">
        <option value="">All Status</option>
        <option value="PENDING">PENDING</option>
        <option value="ACKNOWLEDGED">ACKNOWLEDGED</option>
        <option value="RESOLVED">RESOLVED</option>
      </select>
    </div>
    <div id="reqList"></div>
  </section>

  <script>
    const HI = {
      "Water": "Water / पानी",
      "Food": "Food / भोजन",
      "Meal": "Meal / भोजन",
      "Toilet": "Toilet / शौचालय",
      "Washroom": "Washroom / शौचालय",
      "Medicine": "Medicine / दवा",
      "Medicine request": "Medicine / दवा",
      "Help": "Help / मदद",
      "Assistance": "Assistance / सहायता",
      "Repositioning": "Repositioning / करवट बदलना",
      "Emergency help": "Emergency Help / आपातकालीन मदद",
      "Pain": "Pain / दर्द",
      "Yes": "Yes / हाँ",
      "No": "No / नहीं",
      "Family": "Family / परिवार"
    };
    let alertMode = localStorage.getItem("argus_alert_mode") || "OFF";
    let previousPendingIds = new Set();
    let lastEstopState = false;
    let audioContext;
    const DIR_ARROWS = {
      "FORWARD": "▲",
      "BACKWARD": "▼",
      "LEFT": "◀",
      "RIGHT": "▶",
      "STOP": "■"
    };

    const alertSel = document.getElementById("alertPrefSel");
    if (alertSel) alertSel.value = alertMode;
    function saveAlertPref() {
      alertMode = document.getElementById("alertPrefSel").value;
      localStorage.setItem("argus_alert_mode", alertMode);
      playChime(true);
    }
    function playChime(isEmergency) {
      if (alertMode === "OFF") return;
      if (alertMode === "EMERGENCY_ONLY" && !isEmergency) return;
      try {
        const ctx = audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
        if (ctx.state === "suspended") ctx.resume().catch(() => {});
        const osc = ctx.createOscillator();
        osc.type = "sine"; osc.frequency.value = isEmergency ? 1040 : 880;
        osc.connect(ctx.destination); osc.start();
        osc.stop(ctx.currentTime + (isEmergency ? 0.28 : 0.18));
      } catch (e) {}
    }

    const REQ_TYPES = ["Help", "Pain", "Water", "Food", "Toilet", "Medicine", "Yes", "No", "Family"];
    const btnRow = document.getElementById("simButtons");
    REQ_TYPES.forEach(t => {
      const b = document.createElement("button");
      b.textContent = HI[t] || t;
      if (t === "Help" || t === "Pain") b.className = "emerg";
      b.onclick = async () => {
        const res = await fetch("/api/simulate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({request_type: t})
        });
        const data = await res.json();
        document.getElementById("simStatus").textContent = data.accepted
          ? ("Created " + data.request.request_id + " (" + t + ")")
          : ("Duplicate prevented: " + data.reason);
        refresh();
      };
      btnRow.appendChild(b);
    });

    const SIM_SAFETY = [
      ["POSSIBLE_FALL", "Sim Fall"],
      ["POSSIBLE_SEIZURE", "Sim Seizure"],
      ["NO_RESPONSE", "Sim No Response"],
      ["CAMERA_BLOCKED", "Sim Cam Blocked"]
    ];
    const safetyRow = document.getElementById("simSafetyButtons");
    SIM_SAFETY.forEach(([evType, lbl]) => {
      const b = document.createElement("button");
      b.textContent = lbl + " (SIM)";
      b.className = "emerg";
      b.onclick = async () => {
        const res = await fetch("/api/safety/simulate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({event_type: evType, confidence: 0.88})
        });
        const data = await res.json();
        document.getElementById("simStatus").textContent = data.accepted
          ? ("SIMULATED Event " + data.event.event_id + " (" + evType + ")")
          : ("Notice: " + data.reason);
        refresh();
      };
      safetyRow.appendChild(b);
    });

    async function resumeRestEyes() {
      await fetch("/api/patient/resume_rest", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({source: "argus_care_mobile"})
      });
      document.getElementById("simStatus").textContent = "Requested non-gaze resume from Rest Eyes.";
      refresh();
    }

    async function ackSafety(id) {
      await fetch("/api/safety/" + encodeURIComponent(id) + "/ack", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({acknowledged_by: "argus_care_mobile"})
      });
      refresh();
    }

    async function resolveSafety(id) {
      await fetch("/api/safety/" + encodeURIComponent(id) + "/resolve", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({resolved_by: "argus_care_mobile", note: "Verified in person"})
      });
      refresh();
    }

    async function ackReq(id) {
      await fetch("/api/requests/" + encodeURIComponent(id) + "/ack", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({acknowledged_by: "argus_care_mobile"})
      });
      refresh();
    }

    async function resolveReq(id) {
      await fetch("/api/requests/" + encodeURIComponent(id) + "/resolve", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({resolved_by: "argus_care_mobile", note: "Completed"})
      });
      refresh();
    }

    async function sendQuickReply(msg, reqId) {
      const cleaned = String(msg || "").trim();
      if (!cleaned) return;
      const endpoint = reqId ? ("/api/requests/" + encodeURIComponent(reqId) + "/reply") : "/api/patient/reply";
      await fetch(endpoint, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({message: cleaned, sent_by: "argus_care_mobile"})
      });
      const inp = document.getElementById("customReplyInput");
      if (inp && !reqId) inp.value = "";
      refresh();
    }

    async function addReminder() {
      const title = (document.getElementById("remTitleInput")?.value || "").trim();
      const interval = parseInt(document.getElementById("remIntervalInput")?.value || "60", 10);
      if (!title) return;
      await fetch("/api/reminders", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({title, interval_min: isNaN(interval) ? 60 : interval})
      });
      document.getElementById("remTitleInput").value = "";
      refresh();
    }

    const REPLY_PRESETS = ["Someone is coming", "Please wait", "Request received", "Assistance provided"];
    const replyRow = document.getElementById("quickReplyRow");
    if (replyRow) {
      REPLY_PRESETS.forEach(txt => {
        const b = document.createElement("button");
        b.textContent = txt;
        b.style.background = "#0369a1";
        b.onclick = () => sendQuickReply(txt);
        replyRow.appendChild(b);
      });
    }

    let refreshTimer;
    let refreshInFlight = false;
    async function refresh() {
      if (refreshInFlight) return;
      clearTimeout(refreshTimer);
      refreshInFlight = true;
      try {
        const res = await fetch("/api/state", {cache: "no-store", signal: AbortSignal.timeout(4000)});
        if (res.status === 401) { location.href = "/login"; return; }
        const s = await res.json();
        const badge = document.getElementById("connBadge");
        badge.textContent = s.connection.connected ? "ONLINE / ऑनलाइन" : "OFFLINE / ऑफ़लाइन";
        badge.className = "badge " + (s.connection.connected ? "ok" : "bad");
        reconnectFailures = 0;
        if (wasDisconnected) {
          wasDisconnected = false;
          badge.textContent = "RECONNECTED / जुड़ा";
          badge.className = "badge ok";
        }

        const t = s.telemetry;
        document.getElementById("modeVal").textContent = t.app_mode || "COMMUNICATION";
        document.getElementById("trackVal").textContent = (t.tracking_available || t.hand_tracking_available) ? `AVAILABLE (${((t.tracking_quality || 0)*100).toFixed(0)}%)` : "UNAVAILABLE";
        document.getElementById("modelVal").textContent = `H:${t.hand_model_ok ? "OK" : "NO"} G:${t.gaze_model_ok ? "OK" : "NO"} [${t.gaze_backend || "geo"}] (${t.calibration_quality || "?"})`;
        document.getElementById("handVal").textContent = `${t.hand_gesture} (${((t.hand_confidence || 0)*100).toFixed(0)}%)`;
        document.getElementById("gazeVal").textContent = `${t.eye_state} / ${t.gaze_direction}`;
        document.getElementById("simVal").textContent = `${t.safety_state} -> ${t.simulated_direction}`;
        document.getElementById("motorVal").textContent = t.actual_motor_command + " (DISABLED)";
        const counts = s.counts || {pending: 0, acknowledged: 0, resolved: 0};
        document.getElementById("perfVal").textContent = `${t.fps.toFixed(1)} FPS | P:${counts.pending} A:${counts.acknowledged} R:${counts.resolved || 0}`;

        const camH = s.camera_health || {};
        document.getElementById("camHealthVal").textContent = camH.status && camH.status !== "UNKNOWN" ? camH.status : (t.tracking_available ? "OK" : "UNAVAILABLE");
        const comp = s.companion_status || {};
        document.getElementById("companionVal").textContent = `${comp.expression || "IDLE"} · ${comp.hardware_enabled ? "HW" : "VIRTUAL"}`;
        const cm = s.communication_mode || {};
        const cmBadge = document.getElementById("commModeBadge");
        if (cmBadge) {
          cmBadge.textContent = `MODE: ${cm.layout_mode || "focus4"}${cm.rest_eyes_mode ? " (REST EYES)" : ""}`;
          cmBadge.className = "badge " + (cm.rest_eyes_mode ? "warn" : "ok");
        }
        const latestEl = document.getElementById("latestReqCard");
        if (latestEl) {
          const lr = s.latest_request;
          const rep = s.latest_caregiver_reply;
          latestEl.innerHTML = lr
            ? `<div><span class="badge ${lr.priority === "HIGH" ? "bad" : "warn"}">${escapeHtml(lr.status)}</span> <strong style="margin-left:6px;">${escapeHtml(HI[lr.request_type] || lr.request_type)}</strong> (${escapeHtml(lr.label_hi || "")})</div>
               <div class="notice">Source: ${escapeHtml(lr.source)} · Time: ${escapeHtml(lr.timestamp_utc)} · Delivery: ${escapeHtml(lr.delivery_state || "DELIVERED")} · Ack: ${escapeHtml(lr.acknowledgement_state || lr.status)} · Res: ${escapeHtml(lr.resolution_state || "OPEN")}</div>
               ${rep ? `<div class="notice" style="color:#86efac;">Latest Reply: "${escapeHtml(rep.message)}" (${escapeHtml(rep.timestamp_utc)})</div>` : ""}`
            : "No requests received yet.";
        }
        const wStat = s.watch_status || {};
        const wBadge = document.getElementById("watchOriginBadge");
        if (wBadge) {
          wBadge.textContent = wStat.origin || "SIMULATED";
          wBadge.className = "badge " + (wStat.origin === "LIVE" ? "ok" : "warn");
        }
        const wLine = document.getElementById("watchSummaryLine");
        if (wLine) {
          wLine.textContent = `Source: ${wStat.source_type || "-"} | Cue: ${wStat.cue || "UNAVAILABLE"} (${((wStat.confidence || 0)*100).toFixed(0)}%) | Tracking: ${wStat.tracking_available ? "OK" : "UNAVAILABLE"} | Motion: ${(wStat.motion_score || 0).toFixed(2)} | Model: ${wStat.model_version || "-"}`;
        }
        const remList = document.getElementById("reminderList");
        const remCnt = document.getElementById("reminderCountBadge");
        const rems = s.reminders || [];
        if (remCnt) remCnt.textContent = `${rems.length} configured`;
        if (remList) {
          remList.innerHTML = rems.length
            ? rems.map(rm => `<div>• <strong>${escapeHtml(rm.title)}</strong> (every ${rm.interval_min}m · ${escapeHtml(rm.language)})</div>`).join("")
            : "No reminders configured.";
        }

        // Dedicated Live Mobility & Hand Telemetry panel (read-only)
        const freshEl = document.getElementById("telemFreshBadge");
        freshEl.textContent = s.connection.connected ? "LIVE" : ("STALE" + (s.connection.heartbeat_age_s != null ? ` (${s.connection.heartbeat_age_s.toFixed(1)}s)` : ""));
        freshEl.className = "badge " + (s.connection.connected ? "ok" : "bad");
        const simCmd = t.simulated_direction || "STOP";
        const propCmd = t.proposed_command || "STOP";
        const dispCmd = simCmd !== "STOP" ? simCmd : propCmd;
        document.getElementById("dirArrow").textContent = DIR_ARROWS[dispCmd] || "■";
        document.getElementById("dirLabel").textContent = simCmd !== "STOP" ? ("SIM:" + simCmd) : ("PROP:" + propCmd);
        const box = document.getElementById("dirArrowBox");
        box.style.borderColor = t.emergency_stop ? "#ef4444" : (simCmd !== "STOP" ? "#22c55e" : (propCmd !== "STOP" ? "#f59e0b" : "#334155"));
        document.getElementById("predGestVal").textContent = t.hand_gesture || "NO_HAND";
        document.getElementById("stableGestVal").textContent = t.stable_gesture || "UNKNOWN";
        document.getElementById("confVal").textContent = `${((t.hand_confidence || 0)*100).toFixed(0)}%`;
        document.getElementById("propCmdVal").textContent = propCmd;
        document.getElementById("accSimVal").textContent = simCmd;
        document.getElementById("armedVal").textContent = t.armed ? "YES" : "NO";
        document.getElementById("estopVal").textContent = t.emergency_stop ? "ACTIVE" : "CLEAR";
        document.getElementById("physMotVal").textContent = t.actual_motor_command + " (DISABLED)";
        document.getElementById("handModelVal").textContent = t.active_hand_model || "NONE";
        document.getElementById("rejVal").textContent = t.safety_rejection_reason || "none";
        document.getElementById("telemTsVal").textContent = t.timestamp_utc || "-";

        // Audio alert ONLY on emergency-stop rising transition (never on ordinary movement predictions)
        const curEstop = Boolean(t.emergency_stop);
        if (curEstop && !lastEstopState) {
          playChime(true);
        }
        lastEstopState = curEstop;

        const an = s.analytics || {};
        document.getElementById("analyticsLine").textContent =
          `Total: ${an.total_requests || 0} | High Priority: ${an.high_priority_count || 0} | Mean Resp: ${an.mean_response_time_s != null ? (an.mean_response_time_s + "s") : "N/A"}`;

        const sup = s.safety_supervisor || {state: "NORMAL", mobility_locked: false, events: [], escalation_timeout_s: 30};
        const supBadge = document.getElementById("supBadge");
        if (supBadge) {
          supBadge.textContent = "SAFETY: " + (sup.state || "NORMAL");
          supBadge.className = "badge " + (sup.state === "ALERT_ACTIVE" ? "bad" : (sup.state === "ACKNOWLEDGED" ? "warn" : "ok"));
        }
        document.getElementById("supStateVal").textContent = sup.state || "NORMAL";
        document.getElementById("mobLockVal").textContent = sup.mobility_locked ? "LOCKED (UNSAFE)" : "UNLOCKED (DISARMED)";

        const openSafety = (sup.events || []).filter(ev => ev.state !== "RESOLVED");
        const uBox = document.getElementById("urgentSafetySection");
        const uList = document.getElementById("urgentSafetyList");
        if (openSafety.length > 0) {
          uBox.style.display = "block";
          document.getElementById("mobLockBanner").textContent = sup.mobility_locked
            ? "MOBILITY LOCKED & ARMING BLOCKED (Explicit Resolve Required; Resolving leaves chair DISARMED)"
            : "Alert active (non-mobility warning)";
          uList.innerHTML = openSafety.map(ev => `
            <div class="req-card" style="border-color:#ef4444;">
              <div>
                <span class="badge ${ev.state === "ALERT_ACTIVE" ? "bad" : "warn"}">${ev.state}</span>
                ${ev.simulated ? '<span class="badge warn" style="margin-left:4px;">SIMULATED</span>' : ""}
                <strong style="margin-left:6px;">${ev.event_type}</strong> (${ev.severity})
              </div>
            <div class="notice">ID: ${escapeHtml(ev.event_id)} · Duration: ${ev.duration_s}s · Esc (${sup.escalation_timeout_s || 30}s): ${ev.escalation_triggered ? ("TRIGGERED: " + escapeHtml(ev.escalation_target)) : "arming/monitoring"}</div>
              <div class="notice">${escapeHtml(ev.note || "")}</div>
              <div style="display:flex;gap:8px;margin-top:8px;">
                ${ev.state === "ALERT_ACTIVE" ? `<button class="ack" data-action="ackSafety" data-id="${escapeHtml(ev.event_id)}">Acknowledge / स्वीकार करें</button>` : ""}
                <button class="resolve" data-action="resolveSafety" data-id="${escapeHtml(ev.event_id)}">Resolve / समाधान करें</button>
              </div>
            </div>`).join("");
        } else {
          uBox.style.display = "none";
          uList.innerHTML = "";
        }

        const pendingReqs = s.requests.filter(r => r.status === "PENDING");
        const newPending = pendingReqs.filter(r => !previousPendingIds.has(r.request_id));
        previousPendingIds = new Set(pendingReqs.map(r => r.request_id));
        if (newPending.length) playChime(newPending.some(r => r.priority === "HIGH"));
        const pBox = document.getElementById("pendingSection");
        const pList = document.getElementById("pendingList");
        if (pendingReqs.length > 0) {
          pBox.style.display = "block";
          pList.innerHTML = pendingReqs.map(r => `
            <div class="req-card">
              <div><span class="badge ${r.priority === "HIGH" ? "bad" : "warn"}">${r.priority || "NORMAL"}</span> <strong>${escapeHtml(HI[r.request_type] || r.request_type)}</strong></div>
              <div class="notice">ID: ${escapeHtml(r.request_id)} · ${escapeHtml(r.timestamp_utc)} · ${escapeHtml(r.source)} · Delivery: ${escapeHtml(r.delivery_state || "DELIVERED")}</div>
              <div style="display:flex;gap:8px;margin-top:8px;">
                <button class="ack" data-action="ackReq" data-id="${escapeHtml(r.request_id)}">Acknowledge / स्वीकार करें</button>
                <button class="resolve" data-action="resolveReq" data-id="${escapeHtml(r.request_id)}">Resolve / पूर्ण करें</button>
              </div>
            </div>`).join("");
        } else {
          pBox.style.display = "none";
          pList.innerHTML = "";
        }

        const fq = (document.getElementById("reqFilterQ")?.value || "").toLowerCase();
        const fd = document.getElementById("reqFilterDate")?.value || "";
        const fst = document.getElementById("reqFilterStatus")?.value || "";
        const filteredReqs = s.requests.filter(r => {
          if (fd && !r.timestamp_utc.startsWith(fd)) return false;
          if (fst && r.status !== fst) return false;
          if (fq && !r.request_type.toLowerCase().includes(fq) && !r.request_id.toLowerCase().includes(fq)) return false;
          return true;
        });
        const rList = document.getElementById("reqList");
        rList.innerHTML = filteredReqs.map(r => `
          <div class="req-card">
            <span class="badge ${r.status === "RESOLVED" ? "ok" : (r.status === "ACKNOWLEDGED" ? "ok" : "warn")}">${r.status}</span>
            <span class="badge ${r.priority === "HIGH" ? "bad" : "warn"}" style="margin-left:4px;">${r.priority || "NORMAL"}</span>
            <strong style="margin-left:8px;">${escapeHtml(HI[r.request_type] || r.request_type)}</strong>
            <div class="notice">ID: ${escapeHtml(r.request_id)} · ${escapeHtml(r.timestamp_utc)} · Src: ${escapeHtml(r.source)} · Deliv: ${escapeHtml(r.delivery_state || "DELIVERED")} · Ack: ${escapeHtml(r.acknowledgement_state || r.status)} · Res: ${escapeHtml(r.resolution_state || "OPEN")}${r.acknowledged_by ? (" · By " + escapeHtml(r.acknowledged_by) + (r.response_time_s != null ? (" (" + r.response_time_s + "s)") : "")) : ""}${r.caregiver_reply ? (" · Reply: " + escapeHtml(r.caregiver_reply)) : ""}</div>
            ${r.status !== "RESOLVED" ? `<div style="display:flex;gap:8px;margin-top:6px;"><button class="resolve" data-action="resolveReq" data-id="${escapeHtml(r.request_id)}">Resolve / पूर्ण करें</button></div>` : ""}
          </div>`).join("");
      } catch (e) {
        reconnectFailures += 1;
        wasDisconnected = true;
        const badge = document.getElementById("connBadge");
        badge.textContent = `RECONNECTING (#${reconnectFailures})...`;
        badge.className = "badge warn";
      } finally {
        const delayMs = reconnectFailures === 0 ? 350 : Math.min(3000, 350 * Math.pow(2, Math.min(reconnectFailures, 4)));
        refreshInFlight = false;
        refreshTimer = setTimeout(refresh, delayMs);
      }
    }
    let reconnectFailures = 0;
    let wasDisconnected = false;
    function escapeHtml(value) {
      return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
    }
    const cardActions = {ackReq, resolveReq, ackSafety, resolveSafety};
    document.addEventListener("click", event => {
      const button = event.target.closest("button[data-action][data-id]");
      if (button && Object.hasOwn(cardActions, button.dataset.action)) {
        cardActions[button.dataset.action](button.dataset.id);
      }
    });
    if ("serviceWorker" in navigator) { navigator.serviceWorker.register("/sw.js").catch(() => {}); }
    refresh();
  </script>
</body>
</html>
"""


class CaregiverDashboardServer:
    """ARGUS Care localhost-default or authenticated-LAN ThreadingHTTPServer."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        store: Optional[LocalIoTStateStore] = None,
        enable_lan: bool = False,
        auth_token: Optional[str] = None,
        tls_cert_path: Optional[Path] = None,
        tls_key_path: Optional[Path] = None,
        enable_experimental_controls: bool = True,
    ) -> None:
        is_loopback = host in ("127.0.0.1", "localhost", "::1")
        if (not is_loopback) and (not enable_lan):
            raise ValueError(f"Dashboard must bind to localhost unless enable_lan=True, got {host!r}")
        self.host = host
        self.requested_port = int(port)
        self.store = store or LocalIoTStateStore()
        self.enable_lan = bool(enable_lan)
        self.enable_experimental_controls = enable_experimental_controls
        self.auth: Optional[LANSafetyAuth] = LANSafetyAuth(auth_token) if self.enable_lan else None
        self.ssl_context = build_optional_ssl_context(tls_cert_path, tls_key_path)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.requested_port

    @property
    def url(self) -> str:
        scheme = "https" if self.ssl_context is not None else "http"
        return f"{scheme}://{self.host}:{self.port}"

    @property
    def auth_token(self) -> Optional[str]:
        return self.auth.token if self.auth is not None else None

    def _build_handler(self):
        store = self.store
        auth = self.auth
        experimental = self.enable_experimental_controls
        tls = self.ssl_context is not None

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, data: Dict[str, Any]) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_text(self, code: int, body_txt: str, ctype: str, cookie: Optional[str] = None) -> None:
                body = body_txt.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if cookie:
                    self.send_header("Set-Cookie", cookie)
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON body must be an object")
                return obj

            def _require_auth(self) -> bool:
                if auth is None:
                    return True
                if auth.is_authorized_request(self.headers):
                    return True
                if self.path == "/" or self.path.startswith("/?"):
                    self.send_response(302)
                    self.send_header("Location", "/login")
                    self.end_headers()
                else:
                    self._send_json(401, {"error": "unauthorized", "message": "Authentication required for LAN mode"})
                return False

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/login":
                    self._send_text(200, LOGIN_HTML, "text/html; charset=utf-8")
                    return
                if path == "/manifest.webmanifest":
                    self._send_text(200, MANIFEST_JSON, "application/manifest+json; charset=utf-8")
                    return
                if path == "/sw.js":
                    self._send_text(200, SERVICE_WORKER_JS, "application/javascript; charset=utf-8")
                    return
                if not self._require_auth():
                    return
                if path == "/":
                    html = DASHBOARD_HTML if experimental else DASHBOARD_HTML.replace(
                        'id="demoControls"', 'id="demoControls" style="display:none"'
                    )
                    self._send_text(200, html, "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(200, store.snapshot())
                elif path == "/api/analytics":
                    self._send_json(200, store.analytics_summary())
                elif path == "/api/requests":
                    qs = parse_qs(parsed.query)
                    items = store.filter_requests(
                        query=qs.get("q", qs.get("search", [""]))[0],
                        date_prefix=qs.get("date", qs.get("date_prefix", [""]))[0],
                        status=qs.get("status", [""])[0],
                        priority=qs.get("priority", [""])[0],
                    )
                    self._send_json(200, {"requests": items, "count": len(items)})
                elif path == "/api/requests.csv":
                    csv_txt = store.export_requests_csv()
                    self._send_text(200, csv_txt, "text/csv; charset=utf-8")
                elif path == "/api/health":
                    self._send_json(200, {"ok": True, "connection": store.connection_status(), "module_health": store.health_registry.snapshot()})
                elif path == "/api/safety":
                    self._send_json(200, store.supervisor.snapshot())
                elif path == "/api/watch":
                    snap_w = store.snapshot()
                    self._send_json(
                        200,
                        {
                            "watch_status": snap_w["watch_status"],
                            "camera_health": snap_w["camera_health"],
                            "safety_supervisor": snap_w["safety_supervisor"],
                            "raw_video_streamed": False,
                        },
                    )
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path.startswith("/api/motor"):
                    self._send_json(403, {"error": "motor_control_disabled", "actual_motor_command": "STOP"})
                    return
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"invalid_json:{exc}"})
                    return

                if path == "/login":
                    if auth is None or auth.verify_token(str(body.get("token", ""))):
                        cookie = (
                            f"{LANSafetyAuth.COOKIE_NAME}={auth.create_session_cookie_value()}; Path=/; HttpOnly; SameSite=Lax"
                            if auth is not None
                            else None
                        )
                        if cookie and tls:
                            cookie += "; Secure"
                        self._send_text(200, json.dumps({"ok": True}), "application/json; charset=utf-8", cookie=cookie)
                    else:
                        self._send_json(401, {"ok": False, "error": "invalid_token"})
                    return

                if not self._require_auth():
                    return
                if not experimental and path in ("/api/simulate", "/api/safety/simulate", "/api/patient/resume_rest"):
                    self._send_json(404, {"error": "not_found"})
                    return

                if path == "/api/heartbeat":
                    try:
                        res = store.record_heartbeat(body)
                        self._send_json(200, res)
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/requests":
                    req_type = str(body.get("request_type", ""))
                    try:
                        accepted, reason, rec = store.submit_request(
                            req_type,
                            request_id=body.get("request_id"),
                            source=str(body.get("source", "wheelchair_ui")),
                            note=str(body.get("note", "")),
                        )
                        code = 201 if accepted else 409
                        self._send_json(
                            code,
                            {"accepted": accepted, "reason": reason, "request": rec.to_dict() if rec else None},
                        )
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/simulate":
                    if "telemetry" in body and isinstance(body["telemetry"], dict):
                        try:
                            store.record_heartbeat(body["telemetry"])
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                            return
                    req_type = body.get("request_type")
                    if req_type:
                        try:
                            accepted, reason, rec = store.submit_request(
                                str(req_type),
                                request_id=body.get("request_id"),
                                source="simulated_dashboard_test",
                            )
                            self._send_json(
                                201 if accepted else 200,
                                {"accepted": accepted, "reason": reason, "request": rec.to_dict() if rec else None},
                            )
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                    else:
                        self._send_json(200, {"ok": True, "supported_requests": list(SUPPORTED_CAREGIVER_REQUESTS)})
                elif path.startswith("/api/requests/") and path.endswith("/ack"):
                    parts = path.split("/")
                    if len(parts) == 5:
                        req_id = parts[3]
                        status_str, rec = store.acknowledge_request_checked(
                            req_id,
                            acknowledged_by=str(body.get("acknowledged_by", "caregiver")),
                        )
                        if status_str == "not_found" or rec is None:
                            self._send_json(404, {"error": "request_not_found"})
                        elif status_str in ("already_acknowledged", "already_resolved"):
                            self._send_json(409, {"ok": False, "error": st_msg if False else status_str, "request": rec.to_dict()})
                        else:
                            self._send_json(200, {"ok": True, "request": rec.to_dict()})
                    else:
                        self._send_json(404, {"error": "not_found"})
                elif path.startswith("/api/requests/") and path.endswith("/resolve"):
                    parts = path.split("/")
                    if len(parts) == 5:
                        req_id = parts[3]
                        status_str, rec = store.resolve_request_checked(
                            req_id,
                            resolved_by=str(body.get("resolved_by", "caregiver")),
                            note=str(body.get("note", "")),
                        )
                        if status_str == "not_found" or rec is None:
                            self._send_json(404, {"error": "request_not_found"})
                        elif status_str == "already_resolved":
                            self._send_json(409, {"ok": False, "error": "already_resolved", "request": rec.to_dict()})
                        else:
                            self._send_json(200, {"ok": True, "request": rec.to_dict()})
                    else:
                        self._send_json(404, {"error": "not_found"})
                elif path.startswith("/api/requests/") and path.endswith("/reply"):
                    parts = path.split("/")
                    if len(parts) == 5:
                        req_id = parts[3]
                        try:
                            rep = store.send_caregiver_reply(
                                str(body.get("message", "")),
                                request_id=req_id,
                                sent_by=str(body.get("sent_by", "caregiver")),
                            )
                            self._send_json(200, {"ok": True, "reply": rep})
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                    else:
                        self._send_json(404, {"error": "not_found"})
                elif path == "/api/patient/reply":
                    try:
                        rep = store.send_caregiver_reply(
                            str(body.get("message", "")),
                            request_id=body.get("request_id"),
                            sent_by=str(body.get("sent_by", "caregiver")),
                        )
                        self._send_json(200, {"ok": True, "reply": rep})
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/reminders":
                    try:
                        rem = store.add_reminder_setting(
                            title=str(body.get("title", "")),
                            interval_min=int(body.get("interval_min", 60)),
                            language=str(body.get("language", "en")),
                            enabled=bool(body.get("enabled", True)),
                        )
                        self._send_json(201, {"ok": True, "reminder": rem})
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/safety/simulate":
                    ev_type = str(body.get("event_type", "POSSIBLE_FALL"))
                    try:
                        accepted, reason, ev = store.inject_simulated_safety_event(
                            ev_type,
                            note=str(body.get("note", "SIMULATED Caregiver test")),
                            confidence=float(body.get("confidence", 0.85)),
                        )
                        self._send_json(201 if accepted else 200, {"accepted": accepted, "reason": reason, "event": ev})
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                elif path == "/api/patient/resume_rest":
                    store.trigger_rest_eyes_resume(source=str(body.get("source", "caregiver_dashboard")))
                    self._send_json(200, {"ok": True, "resumed": True})
                elif path == "/api/watch":
                    bad = find_forbidden_keys_recursive(body)
                    if bad:
                        self._send_json(400, {"error": f"forbidden_payload_keys:{bad}"})
                        return
                    try:
                        store.update_watch_status(body)
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    cue_s = str(body.get("cue", "NONE")).upper()
                    conf_v = float(body.get("confidence", 0.0))
                    is_sim = bool(body.get("simulated", str(body.get("origin", "")).upper() == "SIMULATED"))
                    ev_d = None
                    if cue_s in (
                        SafetyEventType.POSSIBLE_FALL.value,
                        SafetyEventType.POSSIBLE_SEIZURE.value,
                        SafetyEventType.NO_RESPONSE.value,
                        SafetyEventType.CAMERA_BLOCKED.value,
                        SafetyEventType.CAMERA_OFFLINE.value,
                    ) and (conf_v >= 0.65 or cue_s.startswith("CAMERA_")):
                        _, _, ev = store.supervisor.raise_event(
                            cue_s,
                            source=f"argus_watch:{body.get('backend_name', 'watch')}:{str(body.get('origin', 'RECORDED')).lower()}",
                            event_id=(str(body["event_id"]) if body.get("event_id") else None),
                            confidence=conf_v,
                            simulated=is_sim,
                            note=str(body.get("detail", f"Watch cue {cue_s}")),
                        )
                        ev_d = ev.to_dict() if ev is not None else None
                    self._send_json(200, {"ok": True, "watch_status": store.snapshot()["watch_status"], "event": ev_d})
                elif path.startswith("/api/safety/") and (path.endswith("/ack") or path.endswith("/resolve")):
                    parts = path.split("/")
                    if len(parts) == 5:
                        ev_id = parts[3]
                        if path.endswith("/ack"):
                            st, ev_d = store.acknowledge_safety_event(
                                ev_id, acknowledged_by=str(body.get("acknowledged_by", "caregiver"))
                            )
                        else:
                            st, ev_d = store.resolve_safety_event(
                                ev_id,
                                resolved_by=str(body.get("resolved_by", "caregiver")),
                                note=str(body.get("note", "")),
                            )
                        if st == "not_found" or ev_d is None:
                            self._send_json(404, {"error": "safety_event_not_found"})
                        elif st in ("already_acknowledged", "already_resolved"):
                            self._send_json(409, {"ok": False, "error": st, "event": ev_d})
                        else:
                            self._send_json(200, {"ok": True, "event": ev_d})
                    else:
                        self._send_json(404, {"error": "not_found"})
                else:
                    self._send_json(404, {"error": "not_found"})

        return _Handler

    def start(self, *, background: bool = True) -> None:
        if self._httpd is not None:
            return
        httpd = ThreadingHTTPServer((self.host, self.requested_port), self._build_handler())
        try:
            if self.ssl_context is not None:
                httpd.socket = self.ssl_context.wrap_socket(httpd.socket, server_side=True)
        except OSError:
            httpd.server_close()
            raise
        self._httpd = httpd
        if background:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        else:
            self._httpd.serve_forever()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
