"""SkyShield AI test suite: signatures, fusion, zones, modules, API,
guardians. Fast unit tests + one end-to-end benchmark integration test."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from skyshield import alerting, detector, guardian, platform as plat
from skyshield import scenes, sensors, signature
from skyshield.tracker import KalmanCV, MultiTracker

FPS = 20.0


def bird_history(n=200, wb=3.5):
    hist = []
    for i in range(n):
        t = i / FPS
        hist.append((i, 60 + 1.6 * i, 180 + 2.2 * math.sin(2 * math.pi * .45 * t),
                     60 * (1 + .34 * math.sin(2 * math.pi * wb * t))))
    return hist


def drone_history(n=200):
    hist, x = [], 60.0
    for i in range(n):
        t = i / FPS
        if 60 <= i < 110:      # hover
            pass
        else:
            x += 2.3
        hist.append((i, x + .55 * math.sin(2 * math.pi * 7.3 * t),
                     180 + .55 * math.sin(2 * math.pi * 8.1 * t), 55.0))
    return hist


# --- AeroSignature ---
def test_wingbeat_detects_bird():
    sig = signature.extract_signatures(bird_history())
    assert sig["wingbeat_bird"] > 0.6
    assert 1.5 <= sig["wingbeat_hz"] <= 8.0

def test_wingbeat_low_for_drone():
    assert signature.extract_signatures(drone_history())["wingbeat_bird"] < 0.45

def test_jitter_high_for_drone():
    assert signature.extract_signatures(drone_history())["jitter_drone"] > 0.5

def test_hover_fraction_drone():
    assert signature.extract_signatures(drone_history())["hover_fraction"] > 0.1

def test_bird_no_hover():
    assert signature.extract_signatures(bird_history())["hover_fraction"] == 0.0

def test_fusion_classifies_bird():
    assert signature.classify(bird_history())["verdict"] == "BIRD"

def test_fusion_classifies_drone():
    assert signature.classify(drone_history())["verdict"] == "DRONE"

def test_confidence_range():
    c = signature.classify(drone_history())["confidence"]
    assert 0.0 <= c <= 1.0

def test_modes_all_run():
    sig = signature.extract_signatures(drone_history())
    for m in ["appearance", "wingbeat", "jitter", "physics", "fusion"]:
        assert 0.0 <= signature.drone_score(sig, m) <= 1.0

def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        signature.drone_score({}, "nope")

# --- detection / tracking ---
def test_background_estimation_shape():
    frames = np.full((22, 360, 640), 180, np.uint8)
    assert detector.estimate_background(frames).shape == (360, 640)

def test_detect_dark_blob():
    bg = np.full((360, 640), 200.0, np.float32)
    frame = np.full((360, 640), 200, np.uint8)
    frame[100:108, 200:210] = 60
    dets = detector.detect_frame(frame, bg, 0)
    assert len(dets) == 1 and abs(dets[0].x - 204) < 3

def test_detect_empty_scene():
    bg = np.full((360, 640), 200.0, np.float32)
    assert detector.detect_frame(np.full((360, 640), 200, np.uint8), bg, 0) == []

def test_kalman_predict_update():
    kf = KalmanCV(10, 10); kf.predict(); pos = kf.update([12, 11])
    assert pos[0] > 10

def test_tracker_keeps_identity():
    tr = MultiTracker(gate=15)
    for i in range(30):
        tr.step(i, [detector.Detection(i, 50 + 2 * i, 100, 50, 90)])
    tracks = tr.finished_tracks(min_len=20)
    assert len(tracks) == 1 and len(tracks[0].history) == 30

def test_tracker_two_objects():
    tr = MultiTracker(gate=15)
    for i in range(30):
        tr.step(i, [detector.Detection(i, 50 + 2 * i, 80, 50, 90),
                    detector.Detection(i, 50 + 2 * i, 260, 50, 90)])
    assert len(tr.finished_tracks(min_len=20)) == 2

# --- alerting ---
def test_zone_entry_prediction():
    eta = alerting.predicted_zone_entry([300, 180], [50, 0], (470, 180), 85)
    assert eta is not None and abs(eta - 1.7) < 0.05

def test_zone_entry_miss():
    assert alerting.predicted_zone_entry([300, 40], [50, 0], (470, 180), 85) is None

def test_zone_entry_inside():
    assert alerting.predicted_zone_entry([470, 180], [0, 0], (470, 180), 85) == 0.0

# --- sensors / fusion ---
def test_fuse_evidence_verdict():
    ev = {"camera": {"score": .9, "confidence": .9, "available": True},
          "rf": {"score": .95, "confidence": .95, "available": True}}
    out = sensors.fuse_evidence(ev)
    assert out["verdict"] == "DRONE" and out["explanation"]["top_driver"]

def test_fuse_unavailable_sensor_ignored():
    ev = {"camera": {"score": .9, "confidence": .9, "available": True},
          "rf": {"score": .5, "confidence": 0.0, "available": False}}
    assert sensors.fuse_evidence(ev)["sensors_used"] == ["camera"]

def test_counterfactual_present():
    ev = {"camera": {"score": .9, "confidence": .9, "available": True},
          "thermal": {"score": .4, "confidence": .8, "available": True}}
    assert sensors.fuse_evidence(ev)["explanation"]["score_without_top_driver"] is not None

def test_simulated_evidence_bundle():
    rng = np.random.default_rng(1)
    ev = sensors.simulate_sensor_evidence("drone", 0.8, rng)
    assert set(ev) == {"camera", "thermal", "rf", "acoustic", "radar"}

def test_register_sensor():
    sensors.register_sensor("lidar_test", .7, .3)
    assert "lidar_test" in sensors.SENSOR_MODELS
    del sensors.SENSOR_MODELS["lidar_test"], sensors.FUSION_WEIGHTS["lidar_test"]

# --- platform / zones / roles / audit / API ---
def test_zone_layers():
    assert plat.zone_layer(50) == "critical"
    assert plat.zone_layer(100) == "inner_alert"
    assert plat.zone_layer(150) == "outer_warning"
    assert plat.zone_layer(300) is None

def test_escalation_ladder():
    assert plat.ESCALATION["critical"][0] == "hq"
    assert plat.ESCALATION["outer_warning"][0] == "site_operator"

def test_audit_log_append_only():
    log = plat.AuditLog(); log.record("x", a=1); log.record("y")
    assert [e["seq"] for e in log.events] == [1, 2]

def test_module_registry_has_five():
    assert set(plat.MODULE_REGISTRY) == {
        "counter_drone", "perimeter_intrusion", "convoy_asset_protection",
        "logistics_inventory", "disaster_relief_mapping"}

def test_api_sites_and_404():
    p = plat.CommandPlatform()
    api = plat.SkyShieldAPI(p, {})
    assert api.handle("GET", "/sites")[0] == 200
    assert api.handle("GET", "/nope")[0] == 404

def test_api_classify():
    api = plat.SkyShieldAPI(plat.CommandPlatform(), {})
    status, out = api.handle("POST", "/classify", {"history": drone_history()})
    assert status == 200 and out["verdict"] == "DRONE"
    assert out["human_decision_required"] is True

def test_api_classify_short_history_rejected():
    api = plat.SkyShieldAPI(plat.CommandPlatform(), {})
    assert api.handle("POST", "/classify", {"history": [[0, 1, 2, 3]]})[0] == 400

def test_command_view_roles():
    p = plat.CommandPlatform()
    assert p.command_view("hq")["role"] == "hq"

# --- guardians (research-driven) ---
class _T:
    tid = 1
    history = drone_history()

def test_lost_track_escalates_near_zone():
    g = guardian.LostTrackGuardian((300.0, 180.0))
    esc = g.on_track_lost(_T(), 0.9)
    assert esc and esc["assumed_crashed"] is False
    assert esc["state"] == "ACTIVE_THREAT_CONE"

def test_lost_track_bird_no_escalation():
    g = guardian.LostTrackGuardian((300.0, 180.0))
    assert g.on_track_lost(_T(), 0.2) is None

def test_far_budget_math():
    assert guardian.far_budget(2, 1800)["false_alerts_per_hour"] == 4.0

def test_remote_id_never_overrides():
    out = guardian.ingest_remote_id({"verdict": "DRONE"}, {"id": "x", "type": "bird"})
    assert out["verdict"] == "DRONE"
    assert out["remote_id_trust"] == "untrusted_cooperative_id_only"

def test_sapient_message_schema():
    m = guardian.to_sapient_message({"track_id": 3, "level": "ALERT",
                                     "layer": "critical", "confidence": .8}, "base-01")
    assert m["message_type"] == "DetectionReport" and m["human_decision_required"]

def test_saturation_triage_groups():
    class T2: tid = 2; history = drone_history()
    sig = signature.extract_signatures(drone_history())
    out = guardian.saturation_triage([("drone", sig, "s", _T()),
                                      ("drone", sig, "s", T2)], (470., 180.))
    assert out["drone_tracks"] == 2 and out["alerts_after_dedup"] >= 1

def test_replay_audit():
    log = plat.AuditLog()
    log.record("track_classified", site="base-01")
    log.record("alert_raised", site_id="base-01")
    r = guardian.replay_audit(log.events)
    assert r["alerts_reconstructed"] == 1 and r["sites_seen"] == ["base-01"]

# --- scenes ---
def test_scenario_suite_shape():
    sc = scenes.build_scenarios(seed=3, T=40)
    assert len(sc) == 5
    assert sum(len(s.objects) for s in sc) == 46
    assert sc[0].frames.shape == (40, 360, 640)

# --- end-to-end integration (full benchmark, measured) ---
def test_end_to_end_benchmark():
    from skyshield.evaluate import run_benchmark
    bench, scenarios, labelled = run_benchmark()
    assert bench["detection"]["f1"] > 0.95
    assert bench["ablation"]["fusion"]["accuracy"] >= \
        bench["ablation"]["appearance"]["accuracy"]
    assert bench["ablation"]["fusion"]["bird_false_alarm_rate"] <= 0.05
    assert bench["alert_lead_time_s_mean"] > 0
    abl = sensors.sensor_ablation(labelled)
    assert abl["full_multisensor"]["accuracy"] >= abl["camera_only"]["accuracy"]
    assert "rf_silent_fiber_optic" in abl
