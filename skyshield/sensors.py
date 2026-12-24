"""Multi-sensor fusion layer (hybrid core of SkyShield AI).

Simulated sensor feeds — clearly labelled simulation. Each sensor model
encodes the real physics/phenomenology that makes it useful, with
availability and confidence, so the fusion logic, weights and ablation
are real code paths ready for hardware feeds:

- camera   : AeroSignature Fusion score from the visual track (real).
- thermal  : multirotor motors/battery run hot vs ambient; birds are warm
             but diffuse. Moderate separation, works at night.
- rf       : control-link / telemetry emissions. Strong when present, but
             autonomous (pre-programmed) drones may emit nothing — modelled
             as 25% unavailability for drones, neutral evidence then.
- acoustic : rotor harmonic stack vs bird calls / wind. Short range.
- radar    : micro-Doppler from spinning rotors vs flapping wings;
             small radar cross-section at range limits confidence.

Fusion is a transparent confidence-weighted sum with configurable weights
(FUSION_WEIGHTS / register_sensor), renormalised over available sensors.
Real-sensor integration path is documented in the README.
"""
from __future__ import annotations

import numpy as np

# sensor -> (drone Beta mean, bird Beta mean, concentration, reliability,
#            drone availability, bird availability)
SENSOR_MODELS = {
    "thermal":  (0.72, 0.38, 9.0, 0.80, 0.97, 0.97),
    "rf":       (0.88, 0.10, 10.0, 0.95, 0.75, 0.98),
    "acoustic": (0.70, 0.30, 8.0, 0.70, 0.90, 0.90),
    "radar":    (0.68, 0.42, 8.0, 0.85, 0.95, 0.95),
}
FUSION_WEIGHTS = {"camera": 1.00, "thermal": 0.55, "rf": 0.85,
                  "acoustic": 0.45, "radar": 0.65}


def register_sensor(name, drone_mean, bird_mean, concentration=8.0,
                    reliability=0.8, drone_availability=0.95,
                    bird_availability=0.95, weight=0.5):
    """Plug a new sensor into the fusion layer without rework."""
    SENSOR_MODELS[name] = (drone_mean, bird_mean, concentration, reliability,
                           drone_availability, bird_availability)
    FUSION_WEIGHTS[name] = weight


def _beta(rng, mean, concentration):
    a = max(mean * concentration, 0.05)
    b = max((1 - mean) * concentration, 0.05)
    return float(rng.beta(a, b))


def simulate_sensor_evidence(kind: str, camera_score: float, rng,
                             sensors=None) -> dict:
    """One track's multi-sensor evidence bundle (simulated feeds)."""
    sensors = sensors or list(SENSOR_MODELS)
    evidence = {"camera": {"score": float(camera_score), "confidence": 0.9,
                           "available": True, "source": "AeroSignature Fusion"}}
    for name in sensors:
        dm, bm, conc, rel, dav, bav = SENSOR_MODELS[name]
        available = rng.random() < (dav if kind == "drone" else bav)
        score = _beta(rng, dm if kind == "drone" else bm, conc) if available else 0.5
        evidence[name] = {"score": score,
                          "confidence": rel if available else 0.0,
                          "available": bool(available),
                          "source": f"simulated {name} feed"}
    return evidence


def fuse_evidence(evidence: dict, weights=None, use=None) -> dict:
    """Transparent confidence-weighted fusion -> one track verdict."""
    weights = weights or FUSION_WEIGHTS
    use = use or list(evidence)
    num = den = 0.0
    contributions = {}
    for name in use:
        ev = evidence.get(name)
        if not ev or not ev["available"]:
            continue
        w = weights.get(name, 0.5) * ev["confidence"]
        contributions[name] = round(w * ev["score"], 4)
        num += w * ev["score"]; den += w
    score = num / den if den else 0.5
    # Transparent explainer: which sensor drove the verdict, and the
    # counterfactual score without it (research: calibrated, auditable
    # fusion — never a raw black-box softmax).
    top = max(contributions, key=contributions.get) if contributions else None
    counterfactual = None
    if top and len(contributions) > 1:
        rest = [n for n in use if n != top]
        counterfactual = round(fuse_evidence(evidence, weights, rest)["drone_score"], 4)
    return {"verdict": "DRONE" if score >= 0.5 else "BIRD",
            "drone_score": float(score),
            "confidence": abs(score - 0.5) * 2.0,
            "contributions": contributions,
            "sensors_used": sorted(contributions),
            "explanation": {"top_driver": top,
                            "score_without_top_driver": counterfactual}}


def sensor_ablation(labelled, early_points=40, seed=11):
    """Camera-only (early track, 3.5 s observation) vs +each sensor vs
    full multi-sensor fusion. Early decision is where extra sensors earn
    their keep: the visual signature is still maturing."""
    from . import signature
    rng = np.random.default_rng(seed)
    bundles = []
    for kind, _sig, _sc, track in labelled:
        early = track.history[:early_points]
        cam = signature.classify(early, "fusion")["drone_score"]
        bundles.append((kind, simulate_sensor_evidence(kind, cam, rng)))
    configs = {"camera_only": ["camera"]}
    for s in SENSOR_MODELS:
        configs[f"camera+{s}"] = ["camera", s]
    configs["full_multisensor"] = ["camera"] + list(SENSOR_MODELS)
    configs["rf_silent_fiber_optic"] = ["camera", "thermal", "acoustic", "radar"]
    out = {}
    for name, use in configs.items():
        tp = fp = tn = fn = 0
        for kind, ev in bundles:
            pred = fuse_evidence(ev, use=use)["verdict"] == "DRONE"
            if kind == "drone" and pred: tp += 1
            elif kind == "drone": fn += 1
            elif pred: fp += 1
            else: tn += 1
        out[name] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                     "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1),
                     "drone_recall": tp / max(tp + fn, 1),
                     "bird_false_alarm_rate": fp / max(fp + tn, 1)}
    return out
