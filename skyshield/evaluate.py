"""End-to-end evaluation: detection, tracking identity, AeroSignature
classification with ablation, and protected-zone alert lead time."""
from __future__ import annotations

import time

import numpy as np

from . import alerting, detector, scenes, signature
from .tracker import MultiTracker

MODES = ["appearance", "wingbeat", "jitter", "physics", "fusion"]


def _match_tracks_to_gt(tracks, objects):
    """Majority ground-truth identity per track + ID-switch count."""
    matched = {}
    switches = 0
    for t in tracks:
        votes = {}
        last = None
        streak_id, streak = None, 0
        for frame, x, y, _ in t.history:
            best, best_d = None, 16.0
            for o in objects:
                if frame < len(o.positions):
                    d = np.hypot(o.positions[frame][0] - x,
                                 o.positions[frame][1] - y)
                    if d < best_d:
                        best, best_d = o, d
            if best is not None:
                votes[best.oid] = votes.get(best.oid, 0) + 1
                # A switch counts only when a new identity persists >=10
                # frames (brief nearest-neighbour flips at crossings are
                # matching noise, not tracker identity loss).
                if best.oid == streak_id:
                    streak += 1
                else:
                    streak_id, streak = best.oid, 1
                if streak == 10:
                    if last is not None and streak_id != last:
                        switches += 1
                    last = streak_id
        if votes:
            oid = max(votes, key=votes.get)
            kind = next(o.kind for o in objects if o.oid == oid)
            matched[t.tid] = {"gt_id": oid, "gt_kind": kind,
                              "purity": votes[oid] / sum(votes.values())}
    return matched, switches


def run_benchmark(seed=7):
    t0 = time.perf_counter()
    scenarios = scenes.build_scenarios(seed=seed)
    gen_s = time.perf_counter() - t0

    det_tot = {"tp": 0, "fp": 0, "fn": 0}
    size_bins = {"tiny_lt4px": [0, 0], "small_4_6px": [0, 0], "medium_gt6px": [0, 0]}
    labelled = []            # (gt_kind, signatures, scenario, track)
    total_switches = 0
    all_alerts = []
    total_frames = 0
    pipe_t0 = time.perf_counter()

    for sc in scenarios:
        per_frame = detector.detect_scenario(sc.frames)
        total_frames += len(sc.frames)
        s = detector.score_detections(per_frame, sc.objects)
        # CWA 18150-style range/size-stratified Pd: recall by apparent size
        for o in sc.objects:
            for i, dets in enumerate(per_frame):
                x, y = o.positions[i]
                if not (0 <= x < 640 and 0 <= y < 360):
                    continue
                b = ("tiny_lt4px" if o.sizes[i] < 4 else
                     "small_4_6px" if o.sizes[i] < 6 else "medium_gt6px")
                size_bins[b][1] += 1
                if any(np.hypot(d.x - x, d.y - y) < 14 for d in dets):
                    size_bins[b][0] += 1
        for k in det_tot:
            det_tot[k] += s[k]
        tracker = MultiTracker(gate=15.0)
        for i, dets in enumerate(per_frame):
            tracker.step(i, dets)
        tracks = tracker.finished_tracks(min_len=50)
        matched, switches = _match_tracks_to_gt(tracks, sc.objects)
        total_switches += switches
        for t in tracks:
            if t.tid in matched and matched[t.tid]["purity"] >= 0.7:
                labelled.append((matched[t.tid]["gt_kind"],
                                 signature.extract_signatures(t.history),
                                 sc.name, t))
        if sc.name == "protected_zone_approach":
            all_alerts = alerting.evaluate_alerts(
                tracks, sc.objects,
                lambda h: signature.classify(h, "fusion"),
                sc.zone_center, sc.zone_radius)
    pipe_s = time.perf_counter() - pipe_t0

    p = det_tot["tp"] / max(det_tot["tp"] + det_tot["fp"], 1)
    r = det_tot["tp"] / max(det_tot["tp"] + det_tot["fn"], 1)

    ablation = {}
    for mode in MODES:
        tp = fp = tn = fn = 0
        for kind, sig, _, _ in labelled:
            pred_drone = signature.drone_score(sig, mode) >= 0.5
            if kind == "drone" and pred_drone: tp += 1
            elif kind == "drone": fn += 1
            elif pred_drone: fp += 1
            else: tn += 1
        ablation[mode] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1),
            "drone_recall": tp / max(tp + fn, 1),
            "bird_false_alarm_rate": fp / max(fp + tn, 1),
            "precision": tp / max(tp + fp, 1),
        }

    leads = [a["lead_time_s"] for a in all_alerts if a.get("lead_time_s")]
    results = {
        "benchmark": "synthetic aerial-scene suite (programmatically generated, labelled synthetic)",
        "scenarios": [s.name for s in scenarios],
        "frames_processed": total_frames,
        "objects_total": sum(len(s.objects) for s in scenarios),
        "drones_total": sum(1 for s in scenarios for o in s.objects if o.kind == "drone"),
        "birds_total": sum(1 for s in scenarios for o in s.objects if o.kind == "bird"),
        "labelled_tracks": len(labelled),
        "detection": {**det_tot, "precision": p, "recall": r,
                      "f1": 2 * p * r / max(p + r, 1e-9)},
        "id_switches": total_switches,
        "ablation": ablation,
        "alerts": all_alerts,
        "alert_lead_time_s_mean": float(np.mean(leads)) if leads else None,
        "pd_by_size_bin": {k: {"detected": v[0], "total": v[1],
                               "pd": v[0] / max(v[1], 1)}
                           for k, v in size_bins.items()},
        "runtime_ms_per_frame": pipe_s * 1000.0 / total_frames,
        "scene_generation_s": gen_s,
        "pipeline_s": pipe_s,
    }
    return results, scenarios, labelled
