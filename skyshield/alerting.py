"""Trajectory prediction and protected-zone alerting.

Detection/alert only: SkyShield raises an operator alert with predicted
zone-entry time; a human decides any response. There is deliberately no
targeting, fire-control or engagement functionality of any kind.
"""
from __future__ import annotations

import numpy as np

FPS = 20.0


def predict_positions(pos, vel, horizon_s: float = 6.0, step_s: float = 0.25):
    steps = int(horizon_s / step_s)
    return [np.asarray(pos, float) + np.asarray(vel, float) * (i * step_s)
            for i in range(steps + 1)]


def predicted_zone_entry(pos, vel, center, radius, horizon_s: float = 6.0):
    """Seconds until predicted entry into the protected zone, else None.
    Solves |p + v t - c|^2 = r^2 for the smallest positive t."""
    p = np.asarray(pos, float) - np.asarray(center, float)
    v = np.asarray(vel, float)
    a = float(v @ v)
    if a < 1e-9:
        return 0.0 if float(p @ p) <= radius ** 2 else None
    b = 2.0 * float(p @ v)
    c = float(p @ p) - radius ** 2
    if c <= 0:
        return 0.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    t = (-b - np.sqrt(disc)) / (2 * a)
    return float(t) if 0 <= t <= horizon_s else None


def evaluate_alerts(tracks, objects, classify_fn, center, radius,
                    min_history: int = 60, horizon_s: float = 6.0):
    """Replay tracks frame by frame; alert the first time a track is both
    classified DRONE (on history so far) and predicted to enter the zone.
    Alert lead time is measured against ground-truth zone entry."""
    alerts = []
    for track in tracks:
        hist = track.history
        alert_frame = None
        for k in range(min_history, len(hist), 5):
            sub = hist[:k]
            frame, x, y, _ = sub[-1]
            if np.hypot(x - center[0], y - center[1]) <= radius:
                break                      # already inside; too late to warn
            recent = sub[-12:]
            dt = max(recent[-1][0] - recent[0][0], 1) / FPS
            vel = [(recent[-1][1] - recent[0][1]) / dt,
                   (recent[-1][2] - recent[0][2]) / dt]
            entry = predicted_zone_entry([x, y], vel, center, radius, horizon_s)
            if entry is None:
                continue
            verdict = classify_fn(sub)
            if verdict["verdict"] == "DRONE":
                alert_frame = frame
                alerts.append({"track_id": track.tid, "alert_frame": int(frame),
                               "predicted_entry_s": round(entry, 2),
                               "confidence": round(verdict["confidence"], 3)})
                break
        # ground-truth entry for the matched object (nearest at alert time)
        if alert_frame is not None:
            hx = {h[0]: (h[1], h[2]) for h in hist}
            ax, ay = hx[alert_frame]
            best, best_d = None, 1e18
            for o in objects:
                if alert_frame < len(o.positions):
                    d = np.hypot(o.positions[alert_frame][0] - ax,
                                 o.positions[alert_frame][1] - ay)
                    if d < best_d:
                        best, best_d = o, d
            entry_frame = None
            if best is not None:
                inside = np.where(np.hypot(best.positions[:, 0] - center[0],
                                           best.positions[:, 1] - center[1])
                                  <= radius)[0]
                entry_frame = int(inside[0]) if len(inside) else None
            alerts[-1]["gt_kind"] = best.kind if best else "unknown"
            alerts[-1]["gt_entry_frame"] = entry_frame
            alerts[-1]["lead_time_s"] = (round((entry_frame - alert_frame) / FPS, 2)
                                         if entry_frame is not None else None)
    return alerts
