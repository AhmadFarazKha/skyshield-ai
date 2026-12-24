"""Research-driven guardians (deep-research findings, 23 Dec 2026).

- LostTrackGuardian: Binyamina lesson (13 Oct 2024) — a drone track was
  lost, assumed crashed, no alarm raised. Here a lost drone track inside
  or near a protected zone ESCALATES with a predicted search/alert cone.
  "Assumed crashed" is a prohibited state.
- Saturation triage: Shahed/Iran saturation lesson — group simultaneous
  tracks, deduplicate alerts, prioritise by zone-entry ETA so operators
  see the most urgent threats first, not a wall of identical alarms.
- RF-silent handling: fiber-optic drones (large-scale use from Aug 2024)
  emit no RF. The platform never depends on RF/Remote ID alone; ASTM
  F3411 Remote ID is ingested as untrusted cooperative ID only and can
  never override a sensor verdict.
- SAPIENT-style adapter: information-level messages (UK Dstl SAPIENT /
  BSI Flex 335 direction) for interoperability with existing systems.
- FAR budget: false alerts per hour of footage — the operational metric
  bird management is judged by, not raw accuracy.
"""
from __future__ import annotations

import numpy as np

from . import alerting, signature
from .platform import LAYER_RADII, zone_layer

FPS = 20.0


class LostTrackGuardian:
    def __init__(self, center, radius=LAYER_RADII["critical"]):
        self.center = np.asarray(center, float)
        self.radius = radius

    def on_track_lost(self, track, verdict_score: float) -> dict | None:
        """Escalate if a drone-classified track is lost near/inside zone."""
        if verdict_score < 0.5 or len(track.history) < 20:
            return None
        frame, x, y, _ = track.history[-1]
        dist = float(np.hypot(x - self.center[0], y - self.center[1]))
        layer = zone_layer(dist)
        if layer is None and dist > LAYER_RADII["outer_warning"] * 1.35:
            return None
        recent = track.history[-12:]
        dt = max(recent[-1][0] - recent[0][0], 1) / FPS
        vel = np.array([(recent[-1][1] - recent[0][1]) / dt,
                        (recent[-1][2] - recent[0][2]) / dt])
        eta = alerting.predicted_zone_entry([x, y], vel, self.center,
                                            self.radius, horizon_s=30.0)
        return {"type": "LOST_TRACK_ESCALATION", "track_id": track.tid,
                "lost_frame": int(frame), "distance_px": round(dist, 1),
                "layer": layer or "approach_corridor",
                "predicted_zone_entry_s": None if eta is None else round(eta, 2),
                "search_cone_deg": 35, "state": "ACTIVE_THREAT_CONE",
                "assumed_crashed": False, "human_decision_required": True}


def saturation_triage(labelled, center, radius=LAYER_RADII["critical"],
                      group_px=110.0):
    """Group simultaneous drone tracks; rank groups by earliest zone ETA."""
    drones = []
    for kind, sig, _sc, track in labelled:
        score = signature.drone_score(sig, "fusion")
        if score < 0.5:
            continue
        frame, x, y, _ = track.history[-1]
        recent = track.history[-12:]
        dt = max(recent[-1][0] - recent[0][0], 1) / FPS
        vel = [(recent[-1][1] - recent[0][1]) / dt,
               (recent[-1][2] - recent[0][2]) / dt]
        eta = alerting.predicted_zone_entry([x, y], vel, center, radius,
                                            horizon_s=60.0)
        drones.append({"track_id": track.tid, "pos": (x, y), "score": score,
                       "eta_s": eta})
    groups = []
    for d in drones:
        placed = False
        for g in groups:
            if any(np.hypot(d["pos"][0] - m["pos"][0],
                            d["pos"][1] - m["pos"][1]) <= group_px
                   for m in g["members"]):
                g["members"].append(d); placed = True; break
        if not placed:
            groups.append({"members": [d]})
    ranked = []
    for g in groups:
        etas = [m["eta_s"] for m in g["members"] if m["eta_s"] is not None]
        ranked.append({"group_size": len(g["members"]),
                       "track_ids": [m["track_id"] for m in g["members"]],
                       "earliest_eta_s": round(min(etas), 2) if etas else None,
                       "max_confidence": round(max(abs(m["score"] - .5) * 2
                                                   for m in g["members"]), 3)})
    ranked.sort(key=lambda g: (g["earliest_eta_s"] is None,
                               g["earliest_eta_s"] if g["earliest_eta_s"] is not None else 1e9))
    for i, g in enumerate(ranked):
        g["priority"] = i + 1
    return {"drone_tracks": len(drones), "groups": ranked,
            "alerts_after_dedup": len(ranked)}


def far_budget(false_alerts: int, footage_seconds: float) -> dict:
    """False alerts per hour — operational bird-management budget metric."""
    per_hour = false_alerts / max(footage_seconds, 1e-9) * 3600.0
    return {"false_alerts": false_alerts,
            "footage_seconds": round(footage_seconds, 1),
            "false_alerts_per_hour": round(per_hour, 3)}


def ingest_remote_id(verdict: dict, remote_id: dict | None) -> dict:
    """ASTM F3411 Remote ID: cooperative, unauthenticated, circumventable.
    Recorded for identification context; NEVER overrides sensor verdict."""
    out = dict(verdict)
    out["remote_id"] = remote_id
    out["remote_id_trust"] = "untrusted_cooperative_id_only"
    return out


def to_sapient_message(alert: dict, site_id: str) -> dict:
    """SAPIENT-style information-level detection/alert message (adapter
    schema inspired by UK Dstl SAPIENT / BSI Flex 335; not a certified
    implementation). Edge nodes send information, not raw video."""
    return {"message_type": "DetectionReport", "standard_style": "SAPIENT/BSI Flex 335 (adapter)",
            "node_id": site_id, "object_id": alert.get("track_id"),
            "classification": "UAV", "alert_level": alert.get("level", "ALERT"),
            "zone_layer": alert.get("layer"), "confidence": alert.get("confidence"),
            "human_decision_required": True}


def replay_audit(events) -> dict:
    """Replay the audit log and reconstruct platform alert state."""
    alerts = [e for e in events if e["type"] == "alert_raised"]
    classified = [e for e in events if e["type"] == "track_classified"]
    return {"events_replayed": len(events), "alerts_reconstructed": len(alerts),
            "tracks_classified": len(classified),
            "sites_seen": sorted({e["site"] for e in classified})}
