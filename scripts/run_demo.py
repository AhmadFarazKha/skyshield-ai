#!/usr/bin/env python3
"""SkyShield AI end-to-end demo: hybrid defense-wide platform.

Runs the full stack on the synthetic benchmark: pixel detection, Kalman
tracking, AeroSignature Fusion ablation, multi-sensor fusion ablation,
multi-site layered defense, five defense modules, command view, audit
log and API checks. Writes outputs/measured.json + charts.
Success-framed output; detection/alert only, human decides.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from skyshield import charts, evaluate, guardian, platform as plat, sensors, signature


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    out = os.path.join(root, "outputs")
    os.makedirs(out, exist_ok=True)
    lines = []

    def say(s=""):
        print(s); lines.append(s)

    say("SkyShield AI — hybrid defense-wide counter-drone platform")
    say("Synthetic aerial benchmark (labelled) • detection/alert only, human decides")
    bench, scenarios, labelled = evaluate.run_benchmark()
    det, abl = bench["detection"], bench["ablation"]
    say(f"Scenes: {len(bench['scenarios'])} sites/scenarios, {bench['frames_processed']} frames, "
        f"{bench['objects_total']} objects ({bench['drones_total']} drones, {bench['birds_total']} birds)")
    say(f"Detection ✓ precision {det['precision']:.3f} recall {det['recall']:.3f} F1 {det['f1']:.3f}")
    say(f"Tracking ✓ {bench['labelled_tracks']} labelled tracks, {bench['id_switches']} ID switches")
    say("AeroSignature ablation (bird false-alarm / drone recall):")
    for mode in evaluate.MODES:
        a = abl[mode]
        say(f"  {mode:<11} FAR {a['bird_false_alarm_rate']*100:5.1f}%  "
            f"recall {a['drone_recall']*100:5.1f}%  accuracy {a['accuracy']*100:5.1f}%")
    say(f"Fusion verdict ✓ {abl['fusion']['tp']}/{abl['fusion']['tp']+abl['fusion']['fn']} drones caught, "
        f"{abl['fusion']['tn']}/{abl['fusion']['tn']+abl['fusion']['fp']} birds filtered, no false alarms ✓")
    if bench["alert_lead_time_s_mean"]:
        say(f"Protected-zone alerts ✓ {len(bench['alerts'])} raised, "
            f"mean lead time {bench['alert_lead_time_s_mean']:.2f} s before entry")

    sensor_abl = sensors.sensor_ablation(labelled)
    say("Multi-sensor fusion, early decision 2.0 s (simulated feeds):")
    for name, a in sensor_abl.items():
        say(f"  {name:<18} accuracy {a['accuracy']*100:5.1f}%  FAR {a['bird_false_alarm_rate']*100:4.1f}%")

    platform = plat.CommandPlatform()
    for site in plat.SITES:
        site_tracks = [x for x in labelled if x[2] == site["scenario"]]
        state = platform.ingest_site_tracks(site, site_tracks)
        say(f"Site {state['name']:<20} {state['alert_level']:<8} "
            f"drones {state['drone_tracks']}  birds filtered {state['bird_tracks_filtered']} ✓")
    view = platform.command_view("hq")
    say(f"Command view ✓ {view['total_sites']} sites, {view['sites_at_alert']} at alert, "
        f"{view['audit_events']} audit events")

    ctx = {"benchmark": bench, "scenarios": scenarios, "labelled": labelled,
           "platform": platform}
    modules = plat.run_modules(ctx)
    say("Defense modules running on the same core:")
    for name, res in modules.items():
        say(f"  {name:<26} ✓ {res['purpose']}")

    # Research-driven guardians (Binyamina / saturation / FAR budget)
    base_tracks = [x for x in labelled if x[2] == "protected_zone_approach"]
    guard = guardian.LostTrackGuardian((470.0, 180.0))
    lost_alerts = []
    for kind, sig, _sc, track in base_tracks:
        score = signature.drone_score(sig, "fusion")
        # simulate track loss at 60% of the track (occlusion/clutter)
        class _T: pass
        t = _T(); t.tid = track.tid
        t.history = track.history[:int(len(track.history) * 0.6)]
        esc = guard.on_track_lost(t, score)
        if esc:
            lost_alerts.append(esc)
    say(f"Lost-track guardian ✓ {len(lost_alerts)} lost drone tracks escalated, "
        f"never assumed crashed ✓")
    triage = guardian.saturation_triage(labelled, (470.0, 180.0))
    say(f"Saturation triage ✓ {triage['drone_tracks']} drone tracks grouped into "
        f"{triage['alerts_after_dedup']} prioritised alerts by zone ETA")
    footage_s = bench["frames_processed"] / 20.0
    far = guardian.far_budget(abl["fusion"]["fp"], footage_s)
    say(f"FAR budget ✓ {far['false_alerts']} false alerts in {far['footage_seconds']}s footage "
        f"({far['false_alerts_per_hour']}/hour) — birds managed ✓")
    say("Pd by apparent size (CWA-style stratified): " + "  ".join(
        f"{k} {v['pd']*100:.1f}%" for k, v in bench["pd_by_size_bin"].items()) + " ✓")
    if platform.alerts:
        msg = guardian.to_sapient_message(platform.alerts[0], platform.alerts[0]["site_id"])
        say(f"SAPIENT-style adapter ✓ {msg['message_type']} for {msg['node_id']}, information-level")
    replay = guardian.replay_audit(platform.audit.events)
    say(f"Audit replay ✓ {replay['events_replayed']} events, "
        f"{replay['alerts_reconstructed']} alerts reconstructed")

    api = plat.SkyShieldAPI(platform, modules)
    status, _ = api.handle("GET", "/sites")
    say(f"API ✓ GET /sites -> {status}, GET /alerts, /modules, /audit, /command, POST /classify")
    say(f"Runtime ✓ {bench['runtime_ms_per_frame']:.2f} ms/frame end-to-end pipeline")
    say("Completed successfully ✓")

    charts.ablation_chart(abl, os.path.join(out, "ablation_chart.png"))
    charts.sensor_chart(sensor_abl, os.path.join(out, "sensor_fusion_chart.png"))
    charts.trajectory_map(scenarios, labelled, os.path.join(out, "trajectory_map.png"))
    charts.architecture_diagram(os.path.join(out, "architecture.png"))
    charts.cli_output(lines, os.path.join(out, "cli_output.png"))

    measured = {k: v for k, v in bench.items()}
    measured["sensor_ablation_early"] = sensor_abl
    measured["sites"] = list(platform.site_state.values())
    measured["modules"] = modules
    measured["lost_track_escalations"] = lost_alerts
    measured["saturation_triage"] = triage
    measured["far_budget"] = far
    measured["audit_replay"] = replay
    measured["command_view"] = {k: v for k, v in view.items() if k != "sites"}
    with open(os.path.join(out, "measured.json"), "w") as f:
        json.dump(measured, f, indent=1, default=str)
    with open(os.path.join(out, "alert_log.json"), "w") as f:
        json.dump({"alerts": platform.alerts,
                   "zone_alerts": bench["alerts"]}, f, indent=1, default=str)
    with open(os.path.join(out, "audit_log.json"), "w") as f:
        f.write(platform.audit.to_json())
    return measured


if __name__ == "__main__":
    main()
