# SkyShield AI — Hybrid Defense-Wide Counter-Drone Platform

**AeroSignature Fusion + multi-sensor fusion + multi-site layered defense,
in one transparent, ablation-benchmarked platform.**

By **Ahmad Faraz Khan**, Senior Full-Stack AI Engineer, Islamabad, Pakistan.

> **Scope and honesty, first.** SkyShield AI is a detection / classification /
> tracking / **alerting** platform. A human decides any response. There is
> **no weaponization, targeting, fire-control, jamming or kill-chain
> functionality anywhere in this codebase**, by design. All results below are
> measured on a **programmatically generated synthetic aerial benchmark**
> (labelled synthetic everywhere) with simulated non-camera sensor feeds.
> They demonstrate the method and the software architecture; they are **not**
> a claim of real-world military performance.

![Architecture](outputs/architecture.png)

## Abstract

Counter-drone (C-UAS) systems fail in practice for a mundane reason: at
useful ranges a drone and a bird are both a handful of dark pixels, so
appearance classifiers raise bird false alarms until operators stop trusting
the system. SkyShield AI attacks that crux directly. Its core method,
**AeroSignature Fusion**, classifies the *track*, not the frame, fusing three
temporal/physical signatures — wingbeat oscillation of apparent size,
rotor micro-jitter with true hover, and trajectory physics — into a
transparent, auditable score. Around that core sits a hybrid, defense-wide
platform: five-sensor fusion (camera, thermal, RF, acoustic, radar),
five protected sites with layered zones, five defense modules on one core,
command roles with an escalation ladder, an append-only audit log with
replay, a JSON API, a lost-track guardian, and saturation triage. On the
synthetic benchmark (1,100 frames, 46 objects), appearance-only
classification reaches 68.9% accuracy with 17.6% drone recall, while
AeroSignature Fusion reaches 100% accuracy, 100% drone recall and a 0% bird
false-alarm rate; protected-zone alerts fire a mean 7.28 s before entry.

## 1. Problem

Low-slow-small aerial targets break single-sensor, single-frame thinking:

- Radar confuses birds and drones; EO/IR fails in poor visibility; acoustic
  is short-range; RF misses non-transmitting drones. Layered multi-sensor
  fusion is the reliable architecture (systematic review, *Drones* 2025/26).
- Bird-vs-drone is solved **temporally/physically**, not by one frame:
  wing-flap vs rotor micro-Doppler (~96% drone-vs-bird, Narayanan et al.,
  *Signals* 2023), radar-track LSTM-Transformer (98.3% test accuracy,
  APSIPA 2025), spatiotemporal video STBRNN (precision .984 / recall .964,
  *Scientific Reports* 2025). Curated-image 98–99% claims collapse on
  distant tiny objects (zero-shot small-target mAP 0.346 in one controlled
  YOLO study).
- Recent wars changed the threat model (defensive lessons only):
  fiber-optic drones emit no RF (large-scale use from Aug 2024), saturation
  attacks exhaust operator attention, night/thermal operations blind
  EO-only systems, and at Binyamina (13 Oct 2024) a drone track was lost,
  assumed crashed, and no alarm was raised. Design must assume RF-silent,
  GPS-denied, night, many-at-once, and **lost-track ≠ gone**.

## 2. Method

### 2.1 AeroSignature Fusion (core contribution)

For each track, three signatures yield transparent [0,1] drone-evidence
scores; fusion is a fixed weighted sum (configurable), so every verdict can
be audited signature by signature:

1. **Wingbeat signature** — birds oscillate in apparent size at wingbeat
   frequency (1.8–5.5 Hz in the benchmark) with glide phases; multirotors
   do not. Measured as FFT peak-power ratio of the blob-area series in the
   1.5–8 Hz band plus oscillation depth.
2. **Micro-jitter / hover signature** — rotor stabilisation leaves small
   high-frequency positional jitter, and multirotors truly hover
   (near-zero smoothed velocity). Birds generally cannot (hovering species
   are a stated limitation).
3. **Trajectory physics** — drones translate laterally, accelerate snappily
   and stop abruptly at waypoints; birds fly smooth, near-constant-airspeed
   arcs. Measured from speed coefficient of variation, abrupt-acceleration
   fraction and jerk.

`drone_score = 0.38·(1 − wingbeat_bird) + 0.30·jitter + 0.32·physics`

### 2.2 Multi-sensor fusion (hybrid core)

Camera (real AeroSignature score) + thermal + RF + acoustic + radar
(simulated feeds with physically-motivated generative models, availability
and confidence — e.g. RF is unavailable for 25% of drones, modelling
autonomous/RF-silent threats). Fusion is a confidence-weighted sum,
renormalised over available sensors, with a **transparent explainer**:
which sensor drove the verdict, and the counterfactual score without it.
New sensors plug in via `register_sensor(...)` with no core rework.
The platform **never depends on RF or Remote ID alone**: ASTM F3411 Remote
ID is ingested as untrusted cooperative ID and can never override a sensor
verdict (fiber-optic lesson).

### 2.3 Platform: multi-site, multi-purpose, command-level

- **Sites**: Main Base, Airfield, Logistics Depot, Border Post, Airfield
  Bird Watch — each with layered zones (outer warning → inner alert →
  critical), aggregated into one command view.
- **Modules** (registry; each actually runs on the scenario data):
  counter-drone, perimeter intrusion, convoy/asset protection, aerial
  logistics inventory counting, disaster-relief mapping coverage.
- **Command**: site operator → sector command → HQ roles, escalation
  ladder by zone layer, append-only audit log of every classification and
  alert, audit **replay**, JSON API (`GET /sites /alerts /modules /audit
  /command`, `POST /classify`).
- **Lost-track guardian**: a drone track lost inside/near a zone escalates
  with a predicted search/alert cone. "Assumed crashed" is a prohibited
  state (Binyamina lesson).
- **Saturation triage**: simultaneous drone tracks are grouped,
  deduplicated and prioritised by zone-entry ETA.
- **FAR budget**: false alerts per hour of footage — the operational
  bird-management metric.
- **Interoperability**: SAPIENT-style information-level adapter messages
  (UK Dstl SAPIENT / BSI Flex 335 direction; adapter schema, not a
  certified implementation) and CWA 18150-style size-stratified Pd
  evaluation.

## 3. Experiments (synthetic benchmark, measured)

Five scenarios / sites, 220 frames each at 20 fps, 640×360, 46 labelled
objects (18 drones, 28 birds): protected-zone approach, bird-flock
crossing, mixed traffic, distant tiny objects, cloud-clutter hover.
Detection processes real rendered pixels (temporal-median background +
blob extraction); tracking is a Kalman constant-velocity multi-tracker.

| Stage | Result |
|---|---|
| Detection | precision 1.000, recall 0.976, F1 0.988 |
| Pd by apparent size | tiny <4px 99.9%, small 4–6px 99.9%, medium >6px 99.6% |
| Tracking | 45 labelled tracks, 5 ID switches |
| Zone alerts | 2 raised, mean lead time **7.28 s** before entry |
| Runtime | ~9.2 ms/frame end-to-end pipeline (CPU) |

### 3.1 Ablation 1 — AeroSignature signatures

| Classifier | Bird false-alarm | Drone recall | Accuracy |
|---|---|---|---|
| Appearance only | 0.0% | 17.6% | 68.9% |
| Wingbeat only | 0.0% | 100.0% | 100.0% |
| Micro-jitter only | 10.7% | 100.0% | 93.3% |
| Trajectory physics only | 7.1% | 82.4% | 88.9% |
| **Full AeroSignature Fusion** | **0.0%** | **100.0%** | **100.0%** |

Appearance collapses at range exactly as the literature predicts; the
temporal/physical signatures separate birds from drones, and fusion keeps
the best of each (jitter/physics alone false-alarm; fused with wingbeat
they do not).

![Ablation](outputs/ablation_chart.png)

### 3.2 Ablation 2 — multi-sensor fusion (early decision, 2.0 s)

| Configuration | Accuracy | Bird FAR |
|---|---|---|
| Camera only | 97.8% | 3.6% |
| Camera + thermal | 100.0% | 0.0% |
| Camera + RF | 100.0% | 0.0% |
| Camera + acoustic | 97.8% | 3.6% |
| Camera + radar | 93.3% | 7.1% |
| **Full multi-sensor fusion** | **100.0%** | **0.0%** |
| RF-silent (fiber-optic) mode | 95.6% | 3.6% |

Honest reading: extra sensors help the early decision, a weak sensor alone
(radar model here) can hurt — the JRC caution that fusion must be calibrated
and ablated, not assumed — and losing RF entirely costs accuracy but the
platform still functions, which is the fiber-optic design requirement.

![Sensor fusion](outputs/sensor_fusion_chart.png)
![Tracks](outputs/trajectory_map.png)

### 3.3 Multi-site and module results

| Site | Alert level | Drones | Birds filtered |
|---|---|---|---|
| Main Base | CRITICAL | 2 | 3 |
| Airfield | CRITICAL | 4 | 6 |
| Logistics Depot | CRITICAL | 5 | 4 |
| Border Post | CRITICAL | 6 | 6 |
| Airfield Bird Watch | CLEAR | 0 | 9 |

Modules: perimeter — 16 layered-zone intrusion alerts, 28 bird tracks
filtered with no alert; convoy — 15 of 17 drone tracks flagged closing on
route; logistics — mean count 8.55 vs 10.18 in-frame ground truth (16.1%
error, honest); disaster mapping — 65.0% grid coverage, 14 cells flagged
for tasking. Lost-track guardian escalated 2/2 simulated lost drone tracks;
saturation triage grouped 17 drone tracks into 4 prioritised alerts;
FAR budget 0 false alerts in 55.0 s footage; audit replay reconstructed
16 alerts from 61 events. 41 tests pass (`python tests/run_tests.py`).

## 4. Related work and design rationale

Peer-reviewed / institutional: airport C-UAS systematic review (*Drones*
2025/26) — layered fusion only; STBRNN (*Sci Rep* 2025) and radar-track
LSTM-Transformer (APSIPA 2025) — temporal verification wins; Narayanan
micro-Doppler (*Signals* 2023) — rotor vs wing-flap periodicity, the radar
analogue of AeroSignature's wingbeat/jitter pair; JRC fusion taxonomy and
SeDaFuV open-source precedent — transparent fusion, ablated; CWA 18150:2024
/ COURAGEOUS — comparable Pd/Pfa test methodology; SAPIENT (BSI Flex 335)
— information-level interoperability; ASTM F3411 — cooperative Remote ID,
unauthenticated. Vendor claims (km-scale ranges, model libraries) are
**not** independently validated and are not relied on here. War lessons
(Ukraine fiber-optic/saturation/night ops, Binyamina lost-track, Karabakh
plot-fusion failure) are used only as defensive detection/alerting design
rationale. Full research report with citations was compiled 23 Dec 2026
and drives the feature set above.

## 5. Limitations

- Synthetic scenes and simulated non-camera sensors: motion/signature
  physics is modelled, not measured from real birds/drones. Perfect
  fusion scores will not transfer as-is to field data.
- Hovering bird species, kites, balloons, and drones mimicking bird
  kinematics are known confusers not in this benchmark.
- Detector is classical background subtraction; production needs a
  small-object detector (YOLO/RF-DETR, tiled inference) and real datasets
  (Anti-UAV, VisDrone, Drone-vs-Bird) with range-stratified evaluation.
- No weather, night-IR imagery, or RF waveform data yet; sensor models
  are generative stand-ins with documented parameters.

## 6. Roadmap

Real-data evaluation (Anti-UAV/Drone-vs-Bird), tiled small-object detector
swap-in, thermal imagery path, acoustic blade-pass features, per-site bird
priors, calibration curves, edge deployment benchmark (Jetson-class),
certified SAPIENT messaging. Roadmap items are labelled roadmap — never
claimed as built.

## 7. Run it

```bash
pip install numpy scipy pillow
python scripts/run_demo.py     # full platform, writes outputs/
python tests/run_tests.py      # 41 tests
```

## Ethics and safety

Detection and alerting only, human decides. No weaponization, targeting,
fire-control, jamming or kill-chain automation. Built for protection of
bases, airfields, depots, border posts, convoys and disaster-relief
operations.

## Author

**Ahmad Faraz Khan** — Senior Full-Stack AI Engineer (Computer Vision,
agentic AI/RAG, FastAPI, React), Islamabad, Pakistan. Open to AI/ML and
Computer Vision roles in Pakistan, the Gulf, and remote worldwide.
