"""
NODDER - driver vigilance console
=================================
A Streamlit front-end for the saved drowsiness model (joblib/pickle bundle).

The bundle holds a scikit-learn Pipeline = StandardScaler -> classifier, plus the
list of feature columns it was trained on.  This app reproduces the project's
feature-engineering step (3-second window -> PERCLOS, closures, yawns, head nod ...),
feeds the selected columns through the pipeline (the scaler runs inside it) and
shows every stage of that journey.

Sources: Live camera (webcam, real-time), Signal lab (simulator), Feature dials, Recording (CSV).
Live camera needs:  pip install streamlit-webrtc mediapipe opencv-python-headless av
(browsers only allow the camera on https:// or http://localhost)

Run:   streamlit run app.py
Model: put drowsiness_model.joblib (or .pkl) next to this file, or in ./models/,
       or upload one from the sidebar.

Optional: for slider colours that match the theme, create .streamlit/config.toml
          [theme]
          base = "dark"
          primaryColor = "#ffb547"
"""
import html
import io
import math
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

# Live-camera dependencies are optional: the rest of the app works without them.
_CV2_ERR = ""
try:
    import cv2
except Exception as _c:  # noqa: BLE001
    cv2, _CV2_ERR = None, f"cv2 failed to import - {type(_c).__name__}: {_c}"
try:
    import av
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
    LIVE_OK = cv2 is not None
    LIVE_ERR = "" if LIVE_OK else _CV2_ERR
except Exception as _e:  # noqa: BLE001
    LIVE_OK, LIVE_ERR = False, f"{type(_e).__name__}: {_e}"

# --------------------------------------------------------------------------------------
# Constants (mirror config.py of the training project)
# --------------------------------------------------------------------------------------
FPS = 15                     # frames per second the features were sampled at
WINDOW = FPS * 3             # the model looks at 3 seconds of behaviour
STRIDE = FPS                 # sliding windows start every 1 second
EAR_THR = 0.21               # eye aspect ratio below this  = eye closed
MAR_THR = 0.50               # mouth aspect ratio above this = yawn
EAR_TARGET = 0.30            # per-person calibration target for "eyes open"
ALARM_P = 0.50               # drowsy probability that raises the alarm
CLOSED_RULE_S = 1.5          # safety rule: eyes shut this long = alarm, model or not
ROW_COLS = ["ear_l", "ear_r", "ear", "mar", "pitch", "yaw", "roll"]

FEATURE_NAMES = ["ear_mean", "ear_min", "ear_std", "ear_p10", "perclos", "longest_closure_s",
                 "closures_per_min", "long_closures", "mean_closure_s", "mar_mean", "mar_max",
                 "yawn_fraction", "longest_yawn_s", "pitch_trend", "pitch_std", "pitch_range",
                 "pitch_speed", "yaw_std", "roll_std"]

# the 12 columns the starter model was trained on (used when a bare pipeline has no saved column list)
STARTER_12 = ["ear_p10", "perclos", "longest_closure_s", "closures_per_min", "long_closures", "mean_closure_s",
              "mar_mean", "mar_max", "yawn_fraction", "longest_yawn_s", "pitch_trend", "pitch_range"]

# name -> (nice label, min, max, default, step, group)
DIALS = {
    "ear_mean":          ("Mean eye openness",        0.0, 0.5, 0.29, 0.01, "Eyes"),
    "ear_min":           ("Lowest eye openness",      0.0, 0.5, 0.15, 0.01, "Eyes"),
    "ear_std":           ("Eye openness wobble",      0.0, 0.2, 0.05, 0.005, "Eyes"),
    "ear_p10":           ("Eye openness, bottom 10%", 0.0, 0.5, 0.26, 0.01, "Eyes"),
    "perclos":           ("PERCLOS (time eyes shut)", 0.0, 1.0, 0.05, 0.01, "Eyes"),
    "longest_closure_s": ("Longest closure (s)",      0.0, 3.0, 0.2, 0.05, "Eyes"),
    "closures_per_min":  ("Closures per minute",      0.0, 60.0, 20.0, 1.0, "Eyes"),
    "long_closures":     ("Closures > 0.5 s",         0.0, 5.0, 0.0, 1.0, "Eyes"),
    "mean_closure_s":    ("Mean closure (s)",         0.0, 3.0, 0.2, 0.05, "Eyes"),
    "mar_mean":          ("Mean mouth opening",       0.0, 1.0, 0.05, 0.01, "Mouth"),
    "mar_max":           ("Widest mouth opening",     0.0, 1.2, 0.10, 0.01, "Mouth"),
    "yawn_fraction":     ("Share of time yawning",    0.0, 1.0, 0.0, 0.01, "Mouth"),
    "longest_yawn_s":    ("Longest yawn (s)",         0.0, 3.0, 0.0, 0.05, "Mouth"),
    "pitch_trend":       ("Head drop (deg, end-start)", -40.0, 40.0, 0.0, 1.0, "Head"),
    "pitch_std":         ("Head nod wobble (deg)",    0.0, 30.0, 1.0, 0.5, "Head"),
    "pitch_range":       ("Head nod range (deg)",     0.0, 60.0, 4.0, 1.0, "Head"),
    "pitch_speed":       ("Head nod speed",           0.0, 10.0, 0.5, 0.1, "Head"),
    "yaw_std":           ("Head turn wobble (deg)",   0.0, 30.0, 2.0, 0.5, "Head"),
    "roll_std":          ("Head tilt wobble (deg)",   0.0, 20.0, 2.0, 0.5, "Head"),
}

PRESETS = {
    "Fresh & alert":      dict(ear=0.30, blinks=1, closure=0.0, yawn=0.0, nod=0,  chat=0.0),
    "Chatting on a call": dict(ear=0.30, blinks=1, closure=0.0, yawn=0.0, nod=0,  chat=1.0),
    "Heavy eyelids":      dict(ear=0.28, blinks=2, closure=0.6, yawn=0.0, nod=6,  chat=0.0),
    "Big yawn":           dict(ear=0.29, blinks=1, closure=0.4, yawn=2.4, nod=0,  chat=0.0),
    "Micro-sleep":        dict(ear=0.30, blinks=1, closure=2.0, yawn=0.0, nod=18, chat=0.0),
    "Nodding off":        dict(ear=0.29, blinks=2, closure=1.2, yawn=1.5, nod=28, chat=0.0),
}


# --------------------------------------------------------------------------------------
# Feature engineering (same maths as features.window_features in the training project)
# --------------------------------------------------------------------------------------
def _runs(mask):
    out, c = [], 0
    for m in mask:
        if m:
            c += 1
        elif c:
            out.append(c)
            c = 0
    if c:
        out.append(c)
    return out


def window_features(a):
    """a: (N, 7) per-frame rows [ear_l, ear_r, ear, mar, pitch, yaw, roll] -> 19 window features."""
    ear, mar, pitch, yaw, roll = a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    closed = ear < EAR_THR
    cr = _runs(closed)
    yr = _runs(mar > MAR_THR)
    dur = len(a) / FPS
    return np.array([
        ear.mean(), ear.min(), ear.std(), np.percentile(ear, 10),
        closed.mean(), max(cr, default=0) / FPS,
        len(cr) / dur * 60, sum(1 for r in cr if r / FPS > 0.5),
        (np.mean(cr) / FPS) if cr else 0.0,
        mar.mean(), mar.max(), (mar > MAR_THR).mean(), max(yr, default=0) / FPS,
        (pitch[-len(pitch) // 3:].mean() - pitch[:len(pitch) // 3].mean()), pitch.std(),
        pitch.max() - pitch.min(), np.abs(np.diff(pitch)).mean(),
        yaw.std(), roll.std()], dtype=np.float32)


def ear_scale(ear_values):
    """Per-person scale so the 90th-percentile (eyes-open) EAR becomes EAR_TARGET."""
    return float(np.clip(EAR_TARGET / max(np.percentile(ear_values, 90), 1e-6), 0.6, 1.8))


# --------------------------------------------------------------------------------------
# Signal simulator (so the model can be explored without a camera)
# --------------------------------------------------------------------------------------
def _close(ear, s, dur, depth):
    dur = max(2, int(dur))
    e = min(len(ear), s + dur)
    if e - s < 2:
        return
    w = np.sin(np.linspace(0, np.pi, e - s)) ** 0.4
    ear[s:e] *= 1 - depth * w


def simulate(ear_open, blinks, closure_s, yawn_s, nod_deg, chat, seed):
    rng = np.random.default_rng(seed)
    n = WINDOW
    t = np.arange(n) / FPS
    ear = ear_open * (1 + rng.normal(0, 0.04, n))
    mar = np.abs(rng.normal(0.04, 0.02, n))
    smooth = lambda k, amp: np.convolve(rng.normal(0, 1, n + k), np.ones(k) / k, "valid")[:n] * amp
    pitch, yaw, roll = smooth(10, 2.0), smooth(8, 3.0), smooth(8, 2.0)

    busy = np.zeros(n, bool)
    c = int(round(closure_s * FPS))
    if c >= 2:                                           # one long closure
        s = min(int(n * 0.30), n - c)
        _close(ear, s, c, 0.92)
        busy[max(0, s - 2):s + c + 2] = True
    for _ in range(int(blinks)):                         # ordinary blinks
        for _try in range(25):
            s = int(rng.integers(0, n - 4))
            if not busy[max(0, s - 1):s + 6].any():
                _close(ear, s, 4, 0.75)
                busy[s:s + 5] = True
                break
    y = int(round(yawn_s * FPS))
    if y >= 3:                                           # yawn: mouth wide, eyes squeezed
        s = min(int(n * 0.45), n - y)
        mar[s:s + y] = np.maximum(mar[s:s + y], 0.85 * np.sin(np.linspace(0, np.pi, y)) ** 0.5)
        ear[s:s + y] *= 0.85
    if chat > 0:                                         # talking: mouth moves but never yawns
        mar += chat * 0.16 * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t + rng.uniform(0, 6)))
    if nod_deg > 0:                                      # head drops, then recovers
        s = int(n * 0.62)
        d = n - s
        pitch[s:] += nod_deg * np.sin(np.linspace(0, np.pi, d)) ** 0.7

    noise = rng.normal(0, 0.01, (n, 2))
    el, er = ear + noise[:, 0], ear + noise[:, 1]
    return np.stack([el, er, (el + er) / 2, np.clip(mar, 0, 1.2), pitch, yaw, roll], 1).astype(np.float32)


def demo_recording(seed=7):
    plan = ["Fresh & alert", "Fresh & alert", "Chatting on a call", "Heavy eyelids",
            "Micro-sleep", "Big yawn", "Nodding off", "Fresh & alert"]
    parts = []
    for i, name in enumerate(plan):
        p = PRESETS[name]
        parts.append(simulate(p["ear"], p["blinks"], p["closure"], p["yawn"], p["nod"], p["chat"], seed + i))
    return np.concatenate(parts, 0)


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent


def find_model_file():
    wanted = ["drowsiness_model.joblib", "drowsiness_model.pkl", "model.pkl", "model.joblib"]
    for folder in (HERE, HERE / "models"):
        for w in wanted:
            if (folder / w).exists():
                return folder / w
    for folder in (HERE, HERE / "models"):
        for pattern in ("*.joblib", "*.pkl"):
            hits = sorted(folder.glob(pattern)) if folder.exists() else []
            if hits:
                return hits[0]
    return None


def _normalise(obj):
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        classes = list(obj.get("classes", ["alert", "drowsy"]))
        idx = obj.get("feature_idx")
        label = str(obj.get("name", type(model).__name__))
    else:
        model = obj
        classes = list(getattr(model, "classes_", ["alert", "drowsy"]))
        idx, label = None, type(model).__name__
    n_in = getattr(model, "n_features_in_", None)
    if idx is None and n_in == len(STARTER_12):          # bare pipeline trained on the starter feature set
        idx = [FEATURE_NAMES.index(n) for n in STARTER_12]
    if idx is None:
        idx = list(range(len(FEATURE_NAMES))) if n_in in (None, len(FEATURE_NAMES)) else None
    if idx is None or (n_in is not None and len(idx) != n_in):
        raise ValueError(f"The model expects {n_in} features but no matching 'feature_idx' list was saved with it.")
    d_idx = classes.index("drowsy") if "drowsy" in classes else len(classes) - 1
    return dict(model=model, classes=classes, idx=list(idx), label=label, d_idx=d_idx)


@st.cache_resource(show_spinner=False)
def load_from_path(path: str, mtime: float):
    return _normalise(joblib.load(path))


@st.cache_resource(show_spinner=False)
def load_from_bytes(data: bytes):
    return _normalise(joblib.load(io.BytesIO(data)))


def find_scaler(model):
    for _, step in getattr(model, "steps", []):
        if hasattr(step, "mean_") and hasattr(step, "scale_"):
            return step
    return None


def final_estimator_name(model):
    steps = getattr(model, "steps", None)
    return type(steps[-1][1]).__name__ if steps else type(model).__name__


# --------------------------------------------------------------------------------------
# Little HTML / SVG helpers
# --------------------------------------------------------------------------------------
def h(s):
    """Collapse indentation / blank lines so Markdown never turns the HTML into a code block."""
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def gauge_svg(p, thr=ALARM_P):
    p = float(np.clip(p, 0, 1))
    hot = p >= thr
    cx, cy, r = 130, 128, 100
    ang = math.pi * (1 - p)
    nx, ny = cx + (r - 22) * math.cos(ang), cy - (r - 22) * math.sin(ang)
    ta = math.pi * (1 - thr)
    t0 = (cx + (r - 14) * math.cos(ta), cy - (r - 14) * math.sin(ta))
    t1 = (cx + (r + 12) * math.cos(ta), cy - (r + 12) * math.sin(ta))
    ticks = ""
    for k in range(0, 11):
        a = math.pi * (1 - k / 10)
        r0, r1 = r + 6, r + (13 if k % 5 == 0 else 9)
        ticks += (f'<line x1="{cx + r0 * math.cos(a):.1f}" y1="{cy - r0 * math.sin(a):.1f}" '
                  f'x2="{cx + r1 * math.cos(a):.1f}" y2="{cy - r1 * math.sin(a):.1f}" '
                  f'stroke="#3a4560" stroke-width="1.5"/>')
    col = "#ff5468" if hot else "#35f0c8"
    return h(f"""
    <svg viewBox="0 0 260 170" class="gauge" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="gg" gradientUnits="userSpaceOnUse" x1="30" y1="0" x2="230" y2="0">
          <stop offset="0" stop-color="#35f0c8"/><stop offset="0.5" stop-color="#ffb547"/><stop offset="1" stop-color="#ff5468"/>
        </linearGradient>
        <filter id="glow"><feGaussianBlur stdDeviation="3.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <path d="M 30 128 A 100 100 0 0 1 230 128" pathLength="100" fill="none" stroke="#151c2e" stroke-width="16" stroke-linecap="round"/>
      <path d="M 30 128 A 100 100 0 0 1 230 128" pathLength="100" fill="none" stroke="url(#gg)" stroke-width="16"
            stroke-linecap="round" stroke-dasharray="{max(p * 100, 0.01):.2f} 100" filter="url(#glow)"/>
      {ticks}
      <line x1="{t0[0]:.1f}" y1="{t0[1]:.1f}" x2="{t1[0]:.1f}" y2="{t1[1]:.1f}" stroke="#ffb547" stroke-width="2.5"/>
      <text x="{t1[0] + 4:.1f}" y="{t1[1] - 4:.1f}" fill="#ffb547" font-family="JetBrains Mono, monospace" font-size="8" letter-spacing="1">ALARM</text>
      <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{col}" stroke-width="3" stroke-linecap="round"/>
      <circle cx="{cx}" cy="{cy}" r="7" fill="#0d111b" stroke="{col}" stroke-width="3"/>
      <text x="{cx}" y="{cy - 38}" text-anchor="middle" fill="{col}" font-family="JetBrains Mono, monospace"
            font-size="34" font-weight="600">{p * 100:.0f}<tspan font-size="16" dy="-10">%</tspan></text>
      <text x="{cx}" y="{cy + 26}" text-anchor="middle" fill="#8793ad" font-family="JetBrains Mono, monospace"
            font-size="9" letter-spacing="2.5">DROWSY PROBABILITY</text>
    </svg>""")


def _runs_idx(mask):
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def trace_svg(y, title, lo, hi, thr, below, color, shade_color):
    W, H, pl, pr, pt, pb = 560, 92, 10, 10, 20, 16
    n = len(y)
    xs = np.linspace(pl, W - pr, n)
    Y = lambda v: pt + (1 - (float(np.clip(v, lo, hi)) - lo) / (hi - lo)) * (H - pt - pb)
    pts = " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xs, y))
    mask = (y < thr) if below else (y > thr)
    shade = "".join(
        f'<rect x="{xs[a]:.1f}" y="{pt}" width="{max(xs[b] - xs[a], 3):.1f}" height="{H - pt - pb}" fill="{shade_color}" opacity="0.22"/>'
        for a, b in _runs_idx(mask))
    secs = "".join(
        f'<text x="{pl + (W - pl - pr) * k / (n / FPS):.1f}" y="{H - 3}" fill="#56627d" font-size="8" '
        f'font-family="JetBrains Mono, monospace" text-anchor="middle">{k}s</text>' for k in range(int(n / FPS) + 1))
    ty = Y(thr)
    return h(f"""
    <svg viewBox="0 0 {W} {H}" class="trace" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
      {shade}
      <line x1="{pl}" x2="{W - pr}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="#ffb547" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>
      <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      <text x="{pl}" y="12" fill="#8793ad" font-size="9" letter-spacing="1.6" font-family="JetBrains Mono, monospace">{html.escape(title)}</text>
      <text x="{W - pr}" y="12" fill="#56627d" font-size="9" text-anchor="end" font-family="JetBrains Mono, monospace">threshold {thr:g}</text>
      {secs}
    </svg>""")


def timeline_svg(probs, pick, title="P(DROWSY) PER 3-SECOND WINDOW", unit="windows"):
    W, H, pl, pr, pt, pb = 560, 120, 10, 10, 14, 16
    n = len(probs)
    xs = np.linspace(pl, W - pr, max(n, 2)) if n > 1 else np.array([W / 2, W / 2])
    Y = lambda v: pt + (1 - float(v)) * (H - pt - pb)
    pts = " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xs, probs))
    area = f"{xs[0]:.1f},{H - pb} {pts} {xs[min(n, len(xs)) - 1]:.1f},{H - pb}"
    ty = Y(ALARM_P)
    px = xs[pick] if n > 1 else xs[0]
    return h(f"""
    <svg viewBox="0 0 {W} {H}" class="trace" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
      <defs><linearGradient id="ta" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff5468" stop-opacity="0.45"/><stop offset="1" stop-color="#ff5468" stop-opacity="0"/></linearGradient></defs>
      <polygon points="{area}" fill="url(#ta)"/>
      <line x1="{pl}" x2="{W - pr}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="#ffb547" stroke-width="1" stroke-dasharray="4 4" opacity="0.8"/>
      <polyline points="{pts}" fill="none" stroke="#ff8a96" stroke-width="2" stroke-linejoin="round"/>
      <line x1="{px:.1f}" x2="{px:.1f}" y1="{pt}" y2="{H - pb}" stroke="#35f0c8" stroke-width="1.5"/>
      <circle cx="{px:.1f}" cy="{Y(probs[pick]):.1f}" r="4.5" fill="#35f0c8"/>
      <text x="{pl}" y="10" fill="#8793ad" font-size="9" letter-spacing="1.6" font-family="JetBrains Mono, monospace">{html.escape(title)}</text>
      <text x="{W - pr}" y="{H - 3}" fill="#56627d" font-size="8" text-anchor="end" font-family="JetBrains Mono, monospace">{n} {unit}</text>
    </svg>""")


def zbars_html(names, values, scaler):
    rows = []
    z = (np.asarray(values, float) - scaler.mean_) / np.where(scaler.scale_ == 0, 1, scaler.scale_)
    for n, v, zz in zip(names, values, z):
        w = min(abs(zz), 4) / 4 * 50
        left = 50 if zz >= 0 else 50 - w
        side = "pos" if zz >= 0 else "neg"
        label = DIALS.get(n, (n,))[0]
        rows.append(
            f'<div class="zrow"><span class="zname">{html.escape(label)}</span>'
            f'<div class="ztrack"><i class="zmid"></i><b class="zfill {side}" style="left:{left:.1f}%;width:{w:.1f}%"></b></div>'
            f'<span class="zval">{v:.2f}<em>{zz:+.1f}&sigma;</em></span></div>')
    return h('<div class="zbars">' + "".join(rows) + "</div>")


def pipeline_html(n_sel, scaler_present, est_name):
    chips = [("3 s of frames", "45 &times; 7 signals"), ("feature engineering", f"{len(FEATURE_NAMES)} window stats"),
             ("column select", f"{n_sel} features")]
    if scaler_present:
        chips.append(("StandardScaler", "z = (x &minus; &mu;) / &sigma;"))
    chips.append((html.escape(est_name), "classifier"))
    chips.append(("p(drowsy)", "0 &ndash; 1"))
    out = '<span class="parrow">&rarr;</span>'.join(
        f'<span class="pchip"><b>{a}</b><small>{b}</small></span>' for a, b in chips)
    return h(f'<div class="pipe">{out}</div>')


# --------------------------------------------------------------------------------------
# LIVE CAMERA: face landmarks -> per-frame signals -> rolling 3 s window
# --------------------------------------------------------------------------------------
# BEGIN-LIVE
R_EYE = [33, 160, 158, 133, 153, 144]          # MediaPipe face-mesh indices: corner, 2 top, corner, 2 bottom
L_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_LOOP = [78, 81, 13, 311, 308, 402, 14, 178]
POSE_IDS = [1, 152, 33, 263, 61, 291]          # nose tip, chin, eye outer corners, mouth corners
POSE_MODEL = np.array([                        # rough 3-D face model (mm); x right, y down, z away from camera
    (0, 0, 0), (0, 75, 25), (-45, -35, 40), (45, -35, 40), (-28, 40, 30), (28, 40, 30)], dtype=np.float64)
CAL_SECONDS = 5.0                              # eyes-open calibration at the start of a live session
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
FALLBACK_ICE = [
    {"urls": ["stun:stun.l.google.com:19302"]},
    {"urls": ["turn:openrelay.metered.ca:80", "turn:openrelay.metered.ca:443",
              "turns:openrelay.metered.ca:443?transport=tcp"],
     "username": "openrelayproject", "credential": "openrelayproject"},   # public relay, may be rate-limited
]


@st.cache_data(ttl=3600, show_spinner=False)
def get_rtc_config():
    """ICE servers for the browser <-> server video link.

    Deployed apps (Streamlit Cloud etc.) sit behind NAT, so STUN alone usually fails and the camera never starts.
    A TURN relay fixes that. Add free credentials from metered.ca to the app's Secrets:
        METERED_APP = "yourapp"          # from yourapp.metered.live
        METERED_API_KEY = "xxxxxxxx"
    """
    try:
        user, cred = st.secrets.get("TURN_USERNAME"), st.secrets.get("TURN_CREDENTIAL")
        if user and cred:                      # static credentials from the Metered "TURN" dashboard
            return {"iceServers": [
                {"urls": "stun:stun.relay.metered.ca:80"},
                {"urls": ["turn:global.relay.metered.ca:80", "turn:global.relay.metered.ca:80?transport=tcp",
                          "turn:global.relay.metered.ca:443", "turns:global.relay.metered.ca:443?transport=tcp"],
                 "username": user, "credential": cred}]}
        app_, key = st.secrets.get("METERED_APP"), st.secrets.get("METERED_API_KEY")
        if app_ and key:
            import json
            url = f"https://{app_}.metered.live/api/v1/turn/credentials?apiKey={key}"
            with urllib.request.urlopen(url, timeout=8) as r:
                servers = json.loads(r.read().decode())
            if servers:
                return {"iceServers": servers}
    except Exception:  # noqa: BLE001
        pass
    return {"iceServers": FALLBACK_ICE}
BEEP_HTML = """<script>try{const c=new (window.AudioContext||window.webkitAudioContext)();
const o=c.createOscillator(),g=c.createGain();o.type='square';o.frequency.value=880;g.gain.value=0.12;
o.connect(g);g.connect(c.destination);o.start();setTimeout(()=>{o.stop();c.close()},320);}catch(e){}</script>"""


def eye_ratio(p, ids):
    a, b, c, d, e, f = (p[i] for i in ids)
    return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-6)


def mouth_ratio(p):
    return ((np.linalg.norm(p[81] - p[178]) + np.linalg.norm(p[13] - p[14]) + np.linalg.norm(p[311] - p[402]))
            / (3 * np.linalg.norm(p[78] - p[308]) + 1e-6))


def _face_model_path():
    path = HERE / "models" / "face_landmarker.task"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(FACE_MODEL_URL, path)
    return path


class FaceTracker:
    """Wraps MediaPipe (classic FaceMesh, or the newer FaceLandmarker if FaceMesh is gone)."""

    def __init__(self):
        import mediapipe as mp
        self._mp = mp
        self._mesh = self._lmk = None
        self.rvec = self.tvec = None
        if hasattr(mp, "solutions"):
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(_face_model_path())),
                running_mode=vision.RunningMode.IMAGE, num_faces=1)
            self._lmk = vision.FaceLandmarker.create_from_options(opts)

    def landmarks(self, bgr):
        """-> (478, 2) pixel coordinates, or None when no face is found."""
        h_, w_ = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self._mesh is not None:
            res = self._mesh.process(rgb)
            lm = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
        else:
            res = self._lmk.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
            lm = res.face_landmarks[0] if res.face_landmarks else None
        if lm is None:
            return None
        return np.array([(q.x * w_, q.y * h_) for q in lm], dtype=np.float64)

    def head_pose(self, pts, w_, h_):
        """pitch (positive = head dropping), yaw, roll in degrees."""
        K = np.array([[w_, 0, w_ / 2], [0, w_, h_ / 2], [0, 0, 1]], dtype=np.float64)
        img = np.ascontiguousarray(pts[POSE_IDS])
        if self.rvec is None:
            ok, rv, tv = cv2.solvePnP(POSE_MODEL, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        else:
            ok, rv, tv = cv2.solvePnP(POSE_MODEL, img, K, None, self.rvec.copy(), self.tvec.copy(), True,
                                      cv2.SOLVEPNP_ITERATIVE)
        if not ok or tv[2] <= 0:
            self.rvec = self.tvec = None
            return 0.0, 0.0, 0.0
        self.rvec, self.tvec = rv, tv
        ax, ay, az = cv2.RQDecomp3x3(cv2.Rodrigues(rv)[0])[0]
        return -float(ax), float(ay), float(az)

    def measure(self, pts, w_, h_):
        """-> one row [ear_l, ear_r, ear, mar, pitch, yaw, roll] (same layout as the training CSV)."""
        el, er = eye_ratio(pts, L_EYE), eye_ratio(pts, R_EYE)
        pitch, yaw, roll = self.head_pose(pts, w_, h_)
        return np.array([el, er, (el + er) / 2, mouth_ratio(pts), pitch, yaw, roll], dtype=np.float32)


class LiveEngine:
    """Thread-safe bridge: the video thread pushes rows, the Streamlit thread reads 3-second windows."""

    def __init__(self):
        self.lock = threading.Lock()
        self.error = ""
        self.alarm = False
        self.hist = deque(maxlen=600)
        self.recalibrate()

    def recalibrate(self):
        with self.lock:
            self.buf = deque()                     # (time, row) - rows already calibrated
            self.cal, self.cal_t0 = [], None
            self.scale, self.base = None, np.zeros(3, np.float32)
            self.last_frame = self.last_face = 0.0
            self.times = deque(maxlen=30)
            self.closed_now = False
            self.hist.clear()

    def update(self, t, m):
        """Called by the video thread for every frame; m is a row or None (no face)."""
        with self.lock:
            self.last_frame = t
            self.times.append(t)
            if m is None:
                return
            if self.last_face and t - self.last_face > 1.0:
                self.buf.clear()                   # never let a window straddle a gap
            self.last_face = t
            if self.scale is None:                 # per-person calibration, like the offline pipeline
                if self.cal_t0 is None:
                    self.cal_t0 = t
                self.cal.append(m)
                self.closed_now = bool(m[2] < EAR_THR)
                if t - self.cal_t0 < CAL_SECONDS or len(self.cal) < 20:
                    return
                a = np.array(self.cal)
                self.scale = ear_scale(a[:, 2])
                self.base = np.median(a[:, 4:7], axis=0).astype(np.float32)   # neutral head pose = 0 deg
                self.cal = []
            r = m.copy()
            r[:3] *= self.scale
            r[4:7] -= self.base
            self.closed_now = bool(r[2] < EAR_THR)
            self.buf.append((t, r))
            while self.buf and t - self.buf[0][0] > 4.0:
                self.buf.popleft()

    def snapshot(self, now):
        with self.lock:
            s = dict(status="idle", progress=0.0, rows=None, closure=0.0, ear=0.0, mar=0.0, fps=0.0, error=self.error)
            if not self.last_frame or now - self.last_frame > 2.0:
                return s
            if len(self.times) > 1 and self.times[-1] > self.times[0]:
                s["fps"] = (len(self.times) - 1) / (self.times[-1] - self.times[0])
            if now - self.last_face > 1.0:
                s["status"] = "noface"
                return s
            if self.scale is None:
                s["status"] = "calibrating"
                s["progress"] = float(np.clip((self.last_face - (self.cal_t0 or self.last_face)) / CAL_SECONDS, 0, 1))
                return s
            if not self.buf:
                s["status"] = "warming"
                return s
            ts = np.array([t for t, _ in self.buf])
            arr = np.array([r for _, r in self.buf])
            s["ear"], s["mar"] = float(arr[-1, 2]), float(arr[-1, 3])
            closed = arr[:, 2] < EAR_THR
            if closed[-1]:                         # how long the eyes have been shut right now
                j = len(closed) - 1
                while j > 0 and closed[j - 1]:
                    j -= 1
                s["closure"] = float(ts[-1] - ts[j] + 1.0 / max(s["fps"], 5.0))
            span = ts[-1] - ts[0]
            s["progress"] = float(np.clip(span / 3.0, 0, 1))
            grid = np.linspace(ts[-1] - (WINDOW - 1) / FPS, ts[-1], WINDOW)
            if ts[0] > grid[0] + 0.15 or (len(ts) > 1 and np.diff(ts).max() > 0.5):
                s["status"] = "warming"
                return s
            s["rows"] = np.stack([np.interp(grid, ts, arr[:, c]) for c in range(7)], 1).astype(np.float32)
            s["status"] = "ok"                     # an exact 45-row window at 15 fps, whatever the camera fps
            return s

    def push_score(self, t, p):
        with self.lock:
            self.hist.append((t, p))

    def smoothed(self, now, win):
        with self.lock:
            v = [p for t, p in self.hist if now - t <= win]
        return float(np.mean(v)) if v else 0.0

    def score_history(self, n):
        with self.lock:
            return np.array([p for _, p in list(self.hist)[-n:]], dtype=float)


if LIVE_OK:
    class DrowsyVideoProcessor(VideoProcessorBase):
        """Runs in the WebRTC thread: landmarks -> row -> engine, and draws the overlay."""

        def __init__(self, engine):
            self.engine, self.tracker, self.pts = engine, None, None

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            h_, w_ = img.shape[:2]
            t = time.monotonic()
            try:
                if self.tracker is None:
                    self.tracker = FaceTracker()
                self.pts = self.tracker.landmarks(img)
                m = self.tracker.measure(self.pts, w_, h_) if self.pts is not None else None
                self.engine.update(t, m)
                self.engine.error = ""
            except Exception as e:  # noqa: BLE001
                self.engine.error = f"Camera pipeline error - {type(e).__name__}: {e}"
            self._draw(img)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        def _draw(self, img):
            teal, red, amber = (200, 240, 53), (104, 84, 255), (71, 181, 255)   # BGR of the theme colours
            if self.pts is not None:
                eye_col = red if self.engine.closed_now else teal
                for ids in (R_EYE, L_EYE):
                    cv2.polylines(img, [self.pts[ids].astype(np.int32)], True, eye_col, 1, cv2.LINE_AA)
                cv2.polylines(img, [self.pts[MOUTH_LOOP].astype(np.int32)], True, amber, 1, cv2.LINE_AA)
            if self.engine.alarm:
                h_, w_ = img.shape[:2]
                cv2.rectangle(img, (0, 0), (w_ - 1, h_ - 1), red, 8)
                cv2.putText(img, "DROWSY", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, red, 3, cv2.LINE_AA)
# END-LIVE


# --------------------------------------------------------------------------------------
# Page + CSS
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="NODDER | Driver Vigilance Console", page_icon="🌙", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;800&family=JetBrains+Mono:wght@400;600&family=Outfit:wght@300;400;500;600&display=swap');
:root{--bg:#070910;--panel:#0d111b;--line:#1c2438;--ink:#e8edf7;--mute:#8793ad;--amber:#ffb547;--teal:#35f0c8;--red:#ff5468;}
.stApp{background:radial-gradient(1100px 560px at 88% -8%,rgba(255,181,71,.09),transparent 60%),
 radial-gradient(900px 520px at -8% 108%,rgba(53,240,200,.08),transparent 60%),var(--bg);color:var(--ink);
 font-family:'Outfit',system-ui,sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.4rem;max-width:1280px;}
h1,h2,h3{font-family:'Syne',sans-serif;}
[data-testid="stSidebar"]{background:#0a0d16;border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--ink);}
[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(13,17,27,.82);border:1px solid var(--line)!important;border-radius:18px;}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,.stRadio label p,.stCheckbox label p,
[data-testid="stSliderThumbValue"]{color:var(--ink)!important;}
[data-testid="stWidgetLabel"] p{font-size:.84rem;}
[data-testid="stSliderThumbValue"]{font-family:'JetBrains Mono',monospace;color:var(--amber)!important;}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"],[data-testid="stCaptionContainer"],.stCaption{color:var(--mute)!important;}
[data-baseweb="select"]>div{background:#10162a!important;border-color:var(--line)!important;}
[data-baseweb="select"] *{color:var(--ink)!important;}
ul[role="listbox"]{background:#10162a!important;}
li[role="option"]{color:var(--ink)!important;background:#10162a!important;}
li[role="option"]:hover{background:#1b2440!important;}
.stButton>button,[data-testid="stFileUploaderDropzone"] button{background:transparent!important;color:var(--amber)!important;
 border:1px solid var(--amber)!important;border-radius:999px;font-family:'JetBrains Mono',monospace;font-size:.78rem;letter-spacing:.06em;}
.stButton>button:hover{background:rgba(255,181,71,.12)!important;}
[data-testid="stFileUploaderDropzone"]{background:#10162a;border:1px dashed #2a3552;border-radius:14px;}
[data-testid="stFileUploaderDropzone"] *{color:var(--ink)!important;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:transparent;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--ink)!important;}
code,pre{font-family:'JetBrains Mono',monospace!important;}
[data-testid="stAlert"]{background:#10162a;border:1px solid var(--line);}
[data-testid="stAlert"] *{color:var(--ink)!important;}

.hero{display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;margin-bottom:1.1rem;}
.brand{display:flex;align-items:center;gap:14px;}
.moon{width:38px;height:38px;border-radius:50%;box-shadow:inset -12px -5px 0 0 var(--amber);filter:drop-shadow(0 0 10px rgba(255,181,71,.45));}
.brand h1{margin:0;font-size:2rem;letter-spacing:.32em;font-weight:800;color:var(--ink);line-height:1;padding:0;}
.brand p{margin:.25rem 0 0;color:var(--mute);font:400 .72rem 'JetBrains Mono',monospace;letter-spacing:.3em;text-transform:uppercase;}
.chips{display:flex;gap:8px;flex-wrap:wrap;}
.chip{font:400 .72rem 'JetBrains Mono',monospace;color:var(--mute);border:1px solid var(--line);border-radius:999px;padding:.35rem .8rem;background:rgba(13,17,27,.7);}
.chip b{color:var(--teal);font-weight:600;}
.ptitle{font:600 .7rem 'JetBrains Mono',monospace;letter-spacing:.26em;color:var(--amber);text-transform:uppercase;margin:.1rem 0 .7rem;}
.ptitle span{color:var(--mute);margin-right:.7rem;}
.gaugewrap{display:flex;justify-content:center;}
.gauge{width:100%;max-width:360px;}
.verdict{border-radius:14px;padding:.9rem 1.1rem;border:1px solid var(--line);background:rgba(16,22,42,.8);}
.verdict h2{margin:0;font-size:1.7rem;letter-spacing:.24em;line-height:1.1;}
.verdict p{margin:.35rem 0 0;color:var(--mute);font-size:.9rem;}
.verdict.ok{border-left:4px solid var(--teal);} .verdict.ok h2{color:var(--teal);}
.verdict.wait{border-left:4px solid var(--amber);} .verdict.wait h2{color:var(--amber);}
.verdict.bad{border-left:4px solid var(--red);animation:pulse 1.6s ease-in-out infinite;} .verdict.bad h2{color:var(--red);}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(255,84,104,.0);}50%{box-shadow:0 0 30px 2px rgba(255,84,104,.35);}}
.reasons{display:flex;gap:8px;flex-wrap:wrap;margin-top:.6rem;}
.reason{font:400 .7rem 'JetBrains Mono',monospace;padding:.2rem .6rem;border-radius:999px;border:1px solid var(--line);color:var(--mute);}
.reason.on{color:#ffd0d6;border-color:var(--red);background:rgba(255,84,104,.12);}
.pipe{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px;}
.pchip{display:flex;flex-direction:column;border:1px solid var(--line);border-radius:10px;padding:.35rem .6rem;background:#0a0e18;min-width:92px;}
.pchip b{font:600 .7rem 'JetBrains Mono',monospace;color:var(--ink);}
.pchip small{font:400 .62rem 'JetBrains Mono',monospace;color:var(--mute);}
.parrow{color:var(--amber);align-self:center;font-family:'JetBrains Mono',monospace;}
.trace{width:100%;height:auto;display:block;margin-bottom:.35rem;background:#0a0e18;border:1px solid var(--line);border-radius:10px;}
.zbars{display:flex;flex-direction:column;gap:5px;}
.zrow{display:grid;grid-template-columns:minmax(120px,190px) 1fr 110px;align-items:center;gap:10px;}
.zname{font-size:.78rem;color:var(--mute);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.ztrack{position:relative;height:9px;border-radius:5px;background:#131a2b;}
.zmid{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#3a4560;}
.zfill{position:absolute;top:0;bottom:0;border-radius:5px;}
.zfill.pos{background:linear-gradient(90deg,#ffb547,#ff5468);} .zfill.neg{background:linear-gradient(270deg,#35f0c8,#3aa7ff);}
.zval{font:400 .74rem 'JetBrains Mono',monospace;color:var(--ink);text-align:right;}
.zval em{font-style:normal;color:var(--mute);margin-left:.45rem;}
.stat{border:1px solid var(--line);border-radius:12px;padding:.5rem .8rem;background:#0a0e18;}
.stat b{display:block;font:600 1.15rem 'JetBrains Mono',monospace;color:var(--ink);}
.stat span{font:400 .66rem 'JetBrains Mono',monospace;color:var(--mute);letter-spacing:.14em;text-transform:uppercase;}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:.6rem;}
.note{color:var(--mute);font-size:.8rem;border-top:1px dashed var(--line);padding-top:.7rem;margin-top:.9rem;}
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Sidebar: model bay
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="ptitle">Model bay</div>', unsafe_allow_html=True)
    up_model = st.file_uploader("Swap in a model (.pkl / .joblib)", type=["pkl", "joblib"], key="model_up")
    st.caption("Only load model files you trust: pickles can run code when opened.")

bundle, load_error, source = None, None, ""
try:
    if up_model is not None:
        bundle, source = load_from_bytes(up_model.getvalue()), up_model.name
    else:
        mf = find_model_file()
        if mf is not None:
            bundle, source = load_from_path(str(mf), mf.stat().st_mtime), str(mf.relative_to(HERE))
except Exception as e:  # noqa: BLE001
    load_error = f"{type(e).__name__}: {e}"

if bundle is None:
    st.markdown(h("""
    <div class="hero"><div class="brand"><span class="moon"></span><div><h1>NODDER</h1><p>driver vigilance console</p></div></div></div>"""),
                unsafe_allow_html=True)
    if load_error:
        st.error(f"Could not open the model file.\n\n{load_error}\n\n"
                 "Tip: install the same scikit-learn version the model was saved with (see requirements.txt).")
    else:
        st.info("No model found. Put `drowsiness_model.joblib` (or a `.pkl`) next to `app.py` or in `./models/`, "
                "or upload one from the sidebar (arrow at the top-left).")
    st.stop()

model, idx, d_idx = bundle["model"], bundle["idx"], bundle["d_idx"]
names = [FEATURE_NAMES[i] for i in idx]
scaler = find_scaler(model)
est_name = final_estimator_name(model)


def predict_drowsy(X):
    return model.predict_proba(np.atleast_2d(X))[:, d_idx]


with st.sidebar:
    st.markdown(f"**{html.escape(bundle['label'])}**")
    st.caption(f"{source} · {est_name} · {len(names)} input features")
    with st.expander("Features the model reads"):
        st.write(", ".join(f"`{n}`" for n in names))
    with st.expander("Pipeline object"):
        st.code(repr(model), language="text")

# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
st.markdown(h(f"""
<div class="hero">
  <div class="brand"><span class="moon"></span><div><h1>NODDER</h1><p>driver vigilance console</p></div></div>
  <div class="chips"><span class="chip">model <b>{html.escape(est_name)}</b></span>
  <span class="chip">inputs <b>{len(names)}</b></span>
  <span class="chip">scaler <b>{'on' if scaler is not None else 'none'}</b></span>
  <span class="chip">window <b>3 s @ {FPS} fps</b></span></div>
</div>"""), unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# State for the simulator
# --------------------------------------------------------------------------------------
def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[f"lab_{k}"] = v


if "preset" not in st.session_state:
    st.session_state["preset"] = "Fresh & alert"
    apply_preset()
st.session_state.setdefault("seed", 11)

left, right = st.columns([1, 1.5], gap="large")

rows = None          # (45, 7) per-frame signals of the window being inspected (if available)
x_sel = None         # the numbers that go into the pipeline
timeline = None      # (probs, picked_index) in recording mode
notes = ""

# --------------------------------------------------------------------------------------
# LEFT - input bay
# --------------------------------------------------------------------------------------
with left:
    with st.container(border=True):
        st.markdown('<div class="ptitle"><span>01</span>Input bay</div>', unsafe_allow_html=True)
        mode = st.radio("Source", ["Live camera", "Signal lab", "Feature dials", "Recording"], horizontal=True,
                        label_visibility="collapsed", key="mode")

        if mode == "Live camera":
            if not LIVE_OK:
                st.error("Live camera needs a few extra packages:\n\n"
                         "`pip install streamlit-webrtc mediapipe opencv-python-headless av`\n\n"
                         f"Then restart the app. ({LIVE_ERR})")
            else:
                if "engine" not in st.session_state:
                    st.session_state["engine"] = LiveEngine()
                engine = st.session_state["engine"]
                st.caption("Press START and allow camera access. Sit as you would while driving and look ahead "
                           "with your eyes open for the first 5 seconds: that calibrates your normal eye openness "
                           "and head position. Then the model scores your face live.")
                webrtc_streamer(
                    key="nodder-cam", mode=WebRtcMode.SENDRECV, rtc_configuration=get_rtc_config(),
                    media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                                                        "frameRate": {"ideal": 30}}, "audio": False},
                    video_processor_factory=lambda: DrowsyVideoProcessor(engine), async_processing=True)
                st.slider("Alarm smoothing (s)", 1, 10, 5, key="live_smooth",
                          help="The alarm uses the model score averaged over this many seconds, so one odd frame "
                               "cannot trigger it. The 'eyes shut' safety rule is instant.")
                st.checkbox("Play alarm sound when drowsy", value=True, key="live_sound")
                if st.button("Recalibrate"):
                    engine.recalibrate()
            notes = ""

        elif mode == "Signal lab":
            st.selectbox("Scenario", list(PRESETS), key="preset", on_change=apply_preset)
            st.slider("Eye openness when awake (EAR)", 0.15, 0.45, step=0.01, key="lab_ear")
            st.slider("Ordinary blinks in 3 s", 0, 6, key="lab_blinks")
            st.slider("Longest eye closure (s)", 0.0, 3.0, step=0.1, key="lab_closure")
            st.slider("Yawn length (s)", 0.0, 3.0, step=0.1, key="lab_yawn")
            st.slider("Head-nod depth (deg)", 0, 40, key="lab_nod")
            st.slider("Chatter (mouth moving, not yawning)", 0.0, 1.0, step=0.05, key="lab_chat")
            if st.button("Re-roll sensor noise"):
                st.session_state["seed"] += 1
            S = st.session_state
            rows = simulate(S["lab_ear"], S["lab_blinks"], S["lab_closure"], S["lab_yawn"],
                            S["lab_nod"], S["lab_chat"], S["seed"])
            feats = window_features(rows)
            x_sel = feats[idx]
            notes = "Synthetic 3-second window built from your sliders, then pushed through the real feature code."

        elif mode == "Feature dials":
            st.caption("Skip the signals and set the engineered features directly.")
            groups = {}
            for n in names:
                groups.setdefault(DIALS.get(n, (n, 0, 1, 0, 0.01, "Other"))[5], []).append(n)
            vals = {}
            for g, members in groups.items():
                with st.expander(g, expanded=(g == "Eyes")):
                    for n in members:
                        label, lo, hi, dflt, step, _ = DIALS.get(n, (n, 0.0, 1.0, 0.0, 0.01, "Other"))
                        vals[n] = st.slider(label, float(lo), float(hi), float(dflt), float(step), key=f"dial_{n}")
            x_sel = np.array([vals[n] for n in names], dtype=np.float32)
            notes = "Values go straight into the scaler and classifier. No signals to draw in this mode."

        else:
            st.caption("Per-frame CSV from collect_data.py: ear_l, ear_r, ear, mar, pitch, yaw, roll (with header row).")
            up_csv = st.file_uploader("Recording", type=["csv"], key="csv_up", label_visibility="collapsed")
            use_demo = st.checkbox("Use the built-in demo recording", value=up_csv is None, disabled=up_csv is not None)
            calibrate = st.checkbox("Per-person EAR calibration", value=True,
                                    help="Rescales eye openness so your open-eye level becomes 0.30, as the live detector does.")
            arr = None
            if up_csv is not None:
                try:
                    arr = np.loadtxt(io.BytesIO(up_csv.getvalue()), delimiter=",", skiprows=1, ndmin=2)
                    if arr.shape[1] < 7:
                        raise ValueError(f"need 7 columns, found {arr.shape[1]}")
                    arr = arr[:, :7].astype(np.float32)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not read that CSV: {e}")
                    arr = None
            elif use_demo:
                arr = demo_recording()
            if arr is not None and len(arr) >= WINDOW:
                if calibrate:
                    arr = arr.copy()
                    arr[:, :3] *= ear_scale(arr[:, 2])
                starts = list(range(0, len(arr) - WINDOW + 1, STRIDE))
                F = np.array([window_features(arr[s:s + WINDOW]) for s in starts])
                probs = predict_drowsy(F[:, idx])
                pick = st.slider("Inspect the window starting at (s)", 0, len(starts) - 1, min(int(np.argmax(probs)), len(starts) - 1),
                                 key=f"pick_{len(starts)}") if len(starts) > 1 else 0
                rows, x_sel = arr[starts[pick]:starts[pick] + WINDOW], F[pick][idx]
                timeline = (probs, pick)
                notes = "Sliding 3-second windows, 1 s apart, scored one by one."
            elif arr is not None:
                st.warning(f"Need at least {WINDOW} frames (3 s). This file has {len(arr)}.")


# --------------------------------------------------------------------------------------
# RIGHT - readout (shared by every mode)
# --------------------------------------------------------------------------------------
def render_panels(p, rows, x_sel, notes, model_on, rule_on, stats=None, timeline=None,
                  tl_title="P(DROWSY) PER 3-SECOND WINDOW", tl_unit="windows"):
    """Gauge + verdict, signal traces and pipeline view for one scored window."""
    drowsy = model_on or rule_on
    with st.container(border=True):
        st.markdown('<div class="ptitle"><span>02</span>Readout</div>', unsafe_allow_html=True)
        g1, g2 = st.columns([1.1, 1], gap="medium")
        with g1:
            st.markdown('<div class="gaugewrap">' + gauge_svg(p) + "</div>", unsafe_allow_html=True)
        with g2:
            if drowsy:
                title, sub, cls = "DROWSY", "This window looks like fatigue. In a real car: take a break.", "bad"
            else:
                title, sub, cls = "ALERT", "Eyes, mouth and head look normal for this window.", "ok"
            st.markdown(h(f"""
            <div class="verdict {cls}"><h2>{title}</h2><p>{sub}</p>
            <div class="reasons">
              <span class="reason {'on' if model_on else ''}">model &ge; {ALARM_P:.0%}</span>
              <span class="reason {'on' if rule_on else ''}">eyes shut &ge; {CLOSED_RULE_S:g} s</span>
            </div></div>"""), unsafe_allow_html=True)
            if stats:
                st.markdown('<div class="stats">' + "".join(
                    f'<div class="stat"><b>{v}</b><span>{k}</span></div>' for v, k in stats) + "</div>",
                    unsafe_allow_html=True)

        if timeline is not None:
            st.markdown(timeline_svg(*timeline, title=tl_title, unit=tl_unit), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="ptitle"><span>03</span>Signal traces</div>', unsafe_allow_html=True)
        if rows is not None:
            st.markdown(trace_svg(rows[:, 2], "EYE ASPECT RATIO (closed below line)", 0.0, 0.5, EAR_THR, True, "#35f0c8", "#ff5468")
                        + trace_svg(rows[:, 3], "MOUTH ASPECT RATIO (yawn above line)", 0.0, 1.0, MAR_THR, False, "#ffb547", "#ffb547")
                        + trace_svg(rows[:, 4], "HEAD PITCH, DEGREES (nod = up)", -10.0, 45.0, 10.0, False, "#7aa2ff", "#7aa2ff"),
                        unsafe_allow_html=True)
        else:
            st.caption("No raw signals in Feature-dials mode. Switch to Signal lab, Recording or Live camera to see them.")

    with st.container(border=True):
        st.markdown('<div class="ptitle"><span>04</span>Inside the pipeline</div>', unsafe_allow_html=True)
        st.markdown(pipeline_html(len(names), scaler is not None, est_name), unsafe_allow_html=True)
        if scaler is not None:
            st.markdown('<div style="height:.7rem"></div>', unsafe_allow_html=True)
            st.markdown(zbars_html(names, x_sel, scaler), unsafe_allow_html=True)
            st.caption("Each bar is the feature after StandardScaler: how many standard deviations "
                       "from the training average (clipped at 4). This is what the classifier actually sees.")
        else:
            st.dataframe({"feature": names, "value": [round(float(v), 3) for v in x_sel]}, hide_index=True)
        st.markdown(h(f"""<div class="note">{html.escape(notes)} One window = 3 seconds. The bundled starter model
        learned from simulated sessions, so treat this as a learning tool, not a safety device.</div>"""),
                    unsafe_allow_html=True)


def status_card(title, sub, cls="wait"):
    st.markdown(h(f'<div class="verdict {cls}"><h2>{html.escape(title)}</h2><p>{html.escape(sub)}</p></div>'),
                unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def alarm_html():
    """Hidden player for alarm.mp3 (looped while the alarm is on); falls back to a synthetic beep."""
    import base64
    for folder in (HERE, HERE / "models"):
        f = folder / "alarm.mp3"
        if f.exists():
            b64 = base64.b64encode(f.read_bytes()).decode()
            return ('<audio id="a" src="data:audio/mpeg;base64,' + b64 + '" loop autoplay></audio>'
                    '<script>const a=document.getElementById("a");a.volume=1;'
                    'a.play().catch(()=>{});</script>')
    return BEEP_HTML


@st.fragment(run_every=0.5)
def live_readout():
    """Re-runs twice a second on its own: pulls the latest camera window and scores it."""
    eng = st.session_state["engine"]
    now = time.monotonic()
    snap = eng.snapshot(now)
    status = snap["status"]
    rule_on = status in ("warming", "ok") and snap["closure"] >= CLOSED_RULE_S
    model_on, p, x = False, 0.0, None
    if status == "ok":
        x = window_features(snap["rows"])[idx]
        eng.push_score(now, float(predict_drowsy(x)[0]))
        p = eng.smoothed(now, float(st.session_state.get("live_smooth", 5)))
        model_on = p >= ALARM_P
    alarm = bool(model_on or rule_on)
    eng.alarm = alarm                                    # read by the video thread for the red frame

    if status == "ok":
        hist = eng.score_history(120)
        stats = [(f"{snap['ear']:.2f}", "EAR now"), (f"{snap['mar']:.2f}", "MAR now"),
                 (f"{snap['closure']:.1f}s", "eyes shut")]
        note = (f"Live camera at ~{snap['fps']:.0f} fps. The gauge shows the model score averaged over the last "
                f"{int(st.session_state.get('live_smooth', 5))} s; the timeline shows the raw per-reading scores.")
        render_panels(p, snap["rows"], x, note, model_on, rule_on, stats=stats,
                      timeline=(hist, len(hist) - 1) if len(hist) > 1 else None,
                      tl_title="P(DROWSY) LIVE, LAST 60 S", tl_unit="readings")
    else:
        with st.container(border=True):
            st.markdown('<div class="ptitle"><span>02</span>Live readout</div>', unsafe_allow_html=True)
            if rule_on:
                status_card("DROWSY", "Eyes have been shut for too long.", "bad")
            elif status == "idle":
                status_card("CAMERA OFF", "Press START in the input bay and allow camera access.")
                if snap["error"]:
                    st.error(snap["error"])
            elif status == "noface":
                status_card("NO FACE", "Keep your face in view of the camera, with light on it.")
            elif status == "calibrating":
                status_card("CALIBRATING", "Look straight ahead with your eyes open for a few seconds.")
                st.progress(float(snap["progress"]))
            else:
                status_card("WARMING UP", "Collecting the first 3-second window.")
                st.progress(float(snap["progress"]))

    if alarm and st.session_state.get("live_sound", True):
        components.html(alarm_html(), height=0)


# --------------------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------------------
if mode == "Live camera":
    with right:
        if LIVE_OK:
            live_readout()
        else:
            st.info("Install the live-camera packages (see the message on the left) to see the readout here.")
else:
    if x_sel is None:
        with right:
            st.info("Waiting for a recording. Upload a CSV or tick the demo option on the left.")
        st.stop()

    p = float(predict_drowsy(x_sel)[0])
    fv = dict(zip(names, [float(v) for v in x_sel]))
    rule_on = fv.get("longest_closure_s", 0.0) >= CLOSED_RULE_S
    model_on = p >= ALARM_P
    stats = None
    if timeline is not None:
        probs, pick = timeline
        stats = [(f"{int((probs >= ALARM_P).sum())}/{len(probs)}", "flagged"),
                 (f"{probs.max():.0%}", "peak"), (f"{probs.mean():.0%}", "average")]
    with right:
        render_panels(p, rows, x_sel, notes, model_on, rule_on, stats=stats, timeline=timeline)
