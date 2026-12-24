# SkyShield AI — Results Summary (measured, synthetic benchmark)

- Benchmark: 5 scenarios/sites, 1,100 frames @20fps, 46 objects (18 drones, 28 birds)
- Detection: precision 1.000, recall 0.976, F1 0.988
- Pd by size: tiny <4px 99.9%, small 4-6px 99.9%, medium >6px 99.6%
- Tracking: 45 labelled tracks, 5 ID switches
- AeroSignature ablation: appearance 68.9% acc / 17.6% recall;
  wingbeat 100/100; jitter 93.3% acc, 10.7% FAR; physics 88.9% acc, 7.1% FAR;
  FUSION 100% acc, 100% recall, 0% bird FAR
- Zone alerts: 2, mean lead 7.28 s; FAR budget 0 false alerts / 55 s footage
- Multi-sensor early (2.0 s): camera 97.8% -> full fusion 100%;
  RF-silent fiber-optic mode 95.6%
- Sites: 4 CRITICAL, 1 CLEAR (bird watch, 9 birds filtered, no alarm)
- Modules: perimeter 16 alerts/28 birds filtered; convoy 15/17 flagged;
  logistics count error 16.1%; disaster coverage 65.0%
- Guardian: 2/2 lost tracks escalated; saturation 17 tracks -> 4 alerts
- Audit replay: 61 events, 16 alerts reconstructed
- Runtime ~9.2 ms/frame; 41 tests pass
- Honest scope: synthetic scenes + simulated sensors; detection/alert only.
