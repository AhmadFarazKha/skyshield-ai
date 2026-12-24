"""SkyShield AI command platform: multi-site layered defense, multi-purpose
module registry, operator roles, escalation ladder, audit log and API.

Design intent (Ahmad, 23 Dec 2026): not a single-unit gadget — a hybrid,
defense-wide platform. One core (detection + tracking + AeroSignature +
multi-sensor fusion) feeds many defense modules across many protected
sites, aggregated into a command view. Detection/alert only at every
level: a human decides any response. No weaponization, targeting or
fire-control functionality exists anywhere in this platform.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import signature

# ---------------------------------------------------------------- sites
LAYER_RADII = {"outer_warning": 175.0, "inner_alert": 120.0, "critical": 85.0}
ESCALATION = {"outer_warning": ("site_operator", "WATCH"),
              "inner_alert": ("sector_command", "ALERT"),
              "critical": ("hq", "CRITICAL")}
ROLES = {"site_operator": 1, "sector_command": 2, "hq": 3}

SITES = [
    {"site_id": "base-01", "name": "Main Base", "type": "base",
     "scenario": "protected_zone_approach", "center": (470.0, 180.0)},
    {"site_id": "airfield-01", "name": "Airfield", "type": "airfield",
     "scenario": "mixed_traffic", "center": (470.0, 180.0)},
    {"site_id": "depot-01", "name": "Logistics Depot", "type": "depot",
     "scenario": "cloud_clutter_hover", "center": (470.0, 180.0)},
    {"site_id": "border-01", "name": "Border Post", "type": "border_post",
     "scenario": "distant_tiny_objects", "center": (470.0, 180.0)},
    {"site_id": "airfield-02", "name": "Airfield Bird Watch", "type": "airfield",
     "scenario": "bird_flock_crossing", "center": (470.0, 180.0)},
]


def zone_layer(distance: float):
    for layer in ("critical", "inner_alert", "outer_warning"):
        if distance <= LAYER_RADII[layer]:
            return layer
    return None


class AuditLog:
    """Append-only audit trail: every detection, alert and decision."""

    def __init__(self):
        self.events = []

    def record(self, event_type, **fields):
        entry = {"seq": len(self.events) + 1, "ts": round(time.time(), 3),
                 "type": event_type, **fields}
        self.events.append(entry)
        return entry

    def to_json(self):
        return json.dumps(self.events, indent=1)


class CommandPlatform:
    def __init__(self, sites=None):
        self.sites = sites or SITES
        self.audit = AuditLog()
        self.site_state = {}
        self.alerts = []

    def ingest_site_tracks(self, site, labelled_tracks):
        """labelled_tracks: [(gt_kind, sig, scenario, track)] for this site.
        Only fusion-classified DRONE tracks raise defense alerts; birds are
        logged as filtered traffic (the false-alarm victory, auditable)."""
        state = {"site_id": site["site_id"], "name": site["name"],
                 "type": site["type"], "alert_level": "CLEAR",
                 "drone_tracks": 0, "bird_tracks_filtered": 0, "alerts": []}
        cx, cy = site["center"]
        for kind, sig, _sc, track in labelled_tracks:
            score = signature.drone_score(sig, "fusion")
            verdict = "DRONE" if score >= 0.5 else "BIRD"
            min_dist = min(np.hypot(h[1] - cx, h[2] - cy) for h in track.history)
            layer = zone_layer(float(min_dist))
            self.audit.record("track_classified", site=site["site_id"],
                              track_id=track.tid, verdict=verdict,
                              drone_score=round(score, 3),
                              closest_layer=layer)
            if verdict == "BIRD":
                state["bird_tracks_filtered"] += 1
                continue
            state["drone_tracks"] += 1
            if layer:
                role, level = ESCALATION[layer]
                alert = {"site_id": site["site_id"], "track_id": track.tid,
                         "layer": layer, "level": level, "escalate_to": role,
                         "confidence": round(abs(score - 0.5) * 2, 3),
                         "human_decision_required": True}
                state["alerts"].append(alert)
                self.alerts.append(alert)
                self.audit.record("alert_raised", **alert)
        levels = [a["level"] for a in state["alerts"]]
        state["alert_level"] = ("CRITICAL" if "CRITICAL" in levels else
                                "ALERT" if "ALERT" in levels else
                                "WATCH" if "WATCH" in levels else "CLEAR")
        self.site_state[site["site_id"]] = state
        return state

    def command_view(self, role="hq"):
        """Role-filtered aggregation: site operators see their level and
        below; sector command sees alerts; HQ sees everything."""
        clearance = ROLES[role]
        visible = []
        for a in self.alerts:
            need = ROLES[a["escalate_to"]]
            if clearance >= need or role == "hq":
                visible.append(a)
        return {"role": role,
                "sites": list(self.site_state.values()),
                "visible_alerts": visible,
                "total_sites": len(self.site_state),
                "sites_at_alert": sum(1 for s in self.site_state.values()
                                      if s["alert_level"] != "CLEAR"),
                "audit_events": len(self.audit.events)}


# ---------------------------------------------------------------- modules
MODULE_REGISTRY = {}


def register_module(name):
    def deco(fn):
        MODULE_REGISTRY[name] = fn
        return fn
    return deco


@register_module("counter_drone")
def mod_counter_drone(ctx):
    a = ctx["benchmark"]["ablation"]["fusion"]
    return {"purpose": "Detect/classify/track drones, alert before zone entry",
            "drone_recall": a["drone_recall"],
            "bird_false_alarm_rate": a["bird_false_alarm_rate"],
            "alert_lead_time_s": ctx["benchmark"]["alert_lead_time_s_mean"],
            "alerts_raised": len(ctx["benchmark"]["alerts"])}


@register_module("perimeter_intrusion")
def mod_perimeter(ctx):
    """Layered-zone intrusions across all sites; birds filtered out."""
    total = sum(len(s["alerts"]) for s in ctx["platform"].site_state.values())
    filtered = sum(s["bird_tracks_filtered"]
                   for s in ctx["platform"].site_state.values())
    return {"purpose": "Layered perimeter zones (outer/inner/critical) per site",
            "drone_intrusion_alerts": total,
            "bird_tracks_filtered_no_alert": filtered,
            "sites_monitored": len(ctx["platform"].site_state)}


@register_module("convoy_asset_protection")
def mod_convoy(ctx):
    """Flag classified-drone tracks closing within 90 px of a convoy route."""
    route = [(80, 300), (240, 270), (400, 240), (560, 210)]
    flagged = checked = 0
    for kind, sig, _sc, track in ctx["labelled"]:
        if signature.drone_score(sig, "fusion") < 0.5:
            continue
        checked += 1
        d = min(np.hypot(h[1] - rx, h[2] - ry)
                for h in track.history[::6] for rx, ry in route)
        if d <= 90:
            flagged += 1
    return {"purpose": "Aerial threat watch over convoy/asset routes",
            "drone_tracks_checked": checked,
            "closing_tracks_flagged": flagged}


@register_module("logistics_inventory")
def mod_logistics(ctx):
    """Aerial inventory counting: detected objects vs ground truth per scene."""
    sc = next(s for s in ctx["scenarios"] if s.name == "mixed_traffic")
    from . import detector
    per_frame = detector.detect_scenario(sc.frames[::20])
    counts = [len(d) for d in per_frame]
    gt = float(np.mean([sum(1 for o in sc.objects
                             if 0 <= o.positions[i][0] < 640
                             and 0 <= o.positions[i][1] < 360)
                         for i in range(0, len(sc.frames), 20)]))
    return {"purpose": "Count vehicles/assets from aerial view for logistics",
            "ground_truth_objects": gt,
            "mean_detected_count": float(np.mean(counts)),
            "count_error_pct": float(abs(np.mean(counts) - gt) / max(gt, 1) * 100)}


@register_module("disaster_relief_mapping")
def mod_disaster(ctx):
    """Coverage assessment: grid cells overflown by classified drones =
    mapped area for relief planning; unmapped cells flagged for tasking."""
    cells, covered = 8 * 5, set()
    for kind, sig, _sc, track in ctx["labelled"]:
        if signature.drone_score(sig, "fusion") < 0.5:
            continue
        for _f, x, y, _a in track.history[::4]:
            covered.add((min(int(x // 80), 7), min(int(y // 72), 4)))
    return {"purpose": "Flood/earthquake/rescue aerial mapping coverage",
            "grid_cells": cells, "cells_mapped": len(covered),
            "coverage_pct": round(len(covered) / cells * 100, 1),
            "cells_flagged_for_tasking": cells - len(covered)}


def run_modules(ctx):
    return {name: fn(ctx) for name, fn in MODULE_REGISTRY.items()}


# ---------------------------------------------------------------- API
class SkyShieldAPI:
    """JSON in/out integration layer for existing defense systems.
    Transport-agnostic: handle(method, path, payload) -> (status, dict).
    Endpoints: GET /sites /alerts /modules /audit /command?role=hq,
    POST /classify {history:[[frame,x,y,area],...]}."""

    def __init__(self, platform, module_results):
        self.platform = platform
        self.module_results = module_results

    def handle(self, method, path, payload=None):
        payload = payload or {}
        if method == "GET" and path == "/sites":
            return 200, {"sites": list(self.platform.site_state.values())}
        if method == "GET" and path == "/alerts":
            return 200, {"alerts": self.platform.alerts}
        if method == "GET" and path == "/modules":
            return 200, {"modules": self.module_results}
        if method == "GET" and path == "/audit":
            return 200, {"events": self.platform.audit.events}
        if method == "GET" and path.startswith("/command"):
            role = payload.get("role", "hq")
            if role not in ROLES:
                return 400, {"error": f"unknown role {role!r}"}
            return 200, self.platform.command_view(role)
        if method == "POST" and path == "/classify":
            hist = [tuple(h) for h in payload.get("history", [])]
            if len(hist) < 32:
                return 400, {"error": "history needs >=32 points"}
            out = signature.classify(hist, "fusion")
            out["signatures"] = {k: round(float(v), 4)
                                 for k, v in out["signatures"].items()}
            out["human_decision_required"] = True
            return 200, out
        return 404, {"error": f"no route {method} {path}"}
