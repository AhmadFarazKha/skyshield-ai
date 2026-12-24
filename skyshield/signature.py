"""AeroSignature Fusion — the SkyShield AI research contribution.

Problem: at operationally useful ranges a drone and a bird are both a
handful of dark pixels. Appearance classifiers collapse there, and bird
false alarms destroy operator trust in counter-drone (C-UAS) systems.

Method: classify the *track*, not the frame, by fusing three temporal /
physical signatures that appearance cannot see:

1. Wingbeat signature  — birds oscillate in apparent size at their wingbeat
   frequency (with glide phases); multirotors do not. Measured as the FFT
   peak-power ratio of the blob-area series in the 1.5-8 Hz band.
2. Micro-jitter / hover signature — rotor stabilisation leaves small
   high-frequency positional jitter, and multirotors truly hover
   (near-zero velocity). Birds (hovering species excepted — a stated
   limitation) cannot. Measured from high-pass position residuals and
   hover fraction.
3. Trajectory physics — drones translate laterally, accelerate snappily
   and stop abruptly at waypoints; birds fly smooth, energy-efficient,
   near-constant-airspeed arcs. Measured from speed variation and jerk.

Each signature yields a transparent [0,1] drone-evidence score; fusion is
a fixed weighted sum (no black box), so every verdict can be audited
signature by signature. evaluate.py ablates each signature against an
appearance-only baseline.
"""
from __future__ import annotations

import numpy as np

FPS = 20.0
WEIGHTS = {"wingbeat": 0.38, "jitter": 0.30, "physics": 0.32}


def _uniform(history):
    """Interpolate (frame,x,y,area) history onto a uniform frame grid."""
    f = np.array([h[0] for h in history], float)
    grid = np.arange(f[0], f[-1] + 1)
    x = np.interp(grid, f, [h[1] for h in history])
    y = np.interp(grid, f, [h[2] for h in history])
    a = np.interp(grid, f, [h[3] for h in history])
    return grid, x, y, a


def _fft_peak_ratio(series, lo, hi):
    s = series - np.mean(series)
    if np.std(s) < 1e-9 or len(s) < 32:
        return 0.0, 0.0
    win = np.hanning(len(s))
    power = np.abs(np.fft.rfft(s * win)) ** 2
    freqs = np.fft.rfftfreq(len(s), d=1.0 / FPS)
    band = (freqs >= lo) & (freqs <= hi)
    total = power[1:].sum()
    if total <= 0 or not band.any():
        return 0.0, 0.0
    peak = np.argmax(power[band])
    return float(power[band][peak] / total), float(freqs[band][peak])


def wingbeat_evidence(area):
    """High for birds. Returns (bird_evidence 0..1, peak_hz)."""
    ratio, hz = _fft_peak_ratio(area / max(np.mean(area), 1e-9), 1.5, 8.0)
    cv = float(np.std(area) / max(np.mean(area), 1e-9))   # oscillation depth
    evidence = float(np.clip(0.65 * min(ratio / 0.30, 1.0)
                             + 0.35 * min(cv / 0.22, 1.0), 0, 1))
    return evidence, hz


def jitter_evidence(x, y):
    """High for multirotors: high-frequency micro-jitter + true hover."""
    def highpass(v, win=5):
        k = np.ones(win) / win
        smooth = np.convolve(np.pad(v, win // 2, mode="edge"), k, mode="valid")
        return v - smooth[:len(v)]
    rx, ry = highpass(x), highpass(y)
    amp = float(np.sqrt(np.mean(rx ** 2 + ry ** 2)))
    ratio, _ = _fft_peak_ratio(rx + ry, 5.0, 9.5)
    k = np.ones(5) / 5
    xs = np.convolve(np.pad(x, 2, mode="edge"), k, mode="valid")[:len(x)]
    ys = np.convolve(np.pad(y, 2, mode="edge"), k, mode="valid")[:len(y)]
    vx, vy = np.gradient(xs) * FPS, np.gradient(ys) * FPS
    speed = np.hypot(vx, vy)
    hover_fraction = float(np.mean(speed < 7.0))
    evidence = float(np.clip(0.45 * min(amp / 0.42, 1.0)
                             + 0.25 * min(ratio / 0.22, 1.0)
                             + 0.30 * min(hover_fraction / 0.16, 1.0), 0, 1))
    return evidence, {"jitter_amp_px": amp, "hover_fraction": hover_fraction}


def physics_evidence(x, y):
    """High for drones: speed variation, abrupt stops, jerk."""
    vx, vy = np.gradient(x) * FPS, np.gradient(y) * FPS
    speed = np.hypot(vx, vy)
    moving = speed[speed > 7.0]
    speed_cv = float(np.std(speed) / max(np.mean(speed), 1e-9))
    accel = np.hypot(np.gradient(vx) * FPS, np.gradient(vy) * FPS)
    jerk = np.abs(np.gradient(accel) * FPS)
    abrupt = float(np.mean(accel > 260.0))          # hard stops / launches
    evidence = float(np.clip(0.45 * min(speed_cv / 0.55, 1.0)
                             + 0.35 * min(abrupt / 0.035, 1.0)
                             + 0.20 * min(np.percentile(jerk, 95) / 9000.0, 1.0),
                             0, 1))
    return evidence, {"speed_cv": speed_cv, "abrupt_fraction": abrupt,
                      "mean_speed_px_s": float(np.mean(moving)) if len(moving) else 0.0}


def appearance_evidence(area):
    """Appearance-only baseline: mean blob area. Deliberately weak — bird
    and drone size distributions overlap almost completely at range."""
    return float(np.clip((72.0 - np.mean(area)) / 85.0, 0, 1))


def extract_signatures(history) -> dict:
    _, x, y, area = _uniform(history)
    wb, hz = wingbeat_evidence(area)
    jt, jt_info = jitter_evidence(x, y)
    ph, ph_info = physics_evidence(x, y)
    return {"wingbeat_bird": wb, "wingbeat_hz": hz,
            "jitter_drone": jt, "physics_drone": ph,
            "appearance_drone": appearance_evidence(area),
            "mean_area": float(np.mean(area)), **jt_info, **ph_info}


def drone_score(sig: dict, mode: str = "fusion") -> float:
    if mode == "appearance":
        return sig["appearance_drone"]
    if mode == "wingbeat":
        return 1.0 - sig["wingbeat_bird"]
    if mode == "jitter":
        return sig["jitter_drone"]
    if mode == "physics":
        return sig["physics_drone"]
    if mode == "fusion":
        return float(WEIGHTS["wingbeat"] * (1.0 - sig["wingbeat_bird"])
                     + WEIGHTS["jitter"] * sig["jitter_drone"]
                     + WEIGHTS["physics"] * sig["physics_drone"])
    raise ValueError(f"unknown mode {mode!r}")


def classify(history, mode: str = "fusion") -> dict:
    sig = extract_signatures(history)
    score = drone_score(sig, mode)
    return {"verdict": "DRONE" if score >= 0.5 else "BIRD",
            "drone_score": score,
            "confidence": abs(score - 0.5) * 2.0,
            "signatures": sig}
