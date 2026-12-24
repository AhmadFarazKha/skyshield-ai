"""Real screenshots/charts generated from the actual benchmark run."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FD = "/usr/share/fonts/truetype/dejavu/"
def F(n, s): return ImageFont.truetype(FD + n, s)
S, B, M = "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"
BG, PANEL, TXT, MUT = (13, 17, 23), (22, 27, 34), (230, 237, 243), (139, 148, 158)
GRN, BLU, YEL, RED = (63, 185, 80), (88, 166, 255), (210, 153, 34), (248, 81, 73)


def _canvas(title, subtitle):
    img = Image.new("RGB", (1280, 720), BG); d = ImageDraw.Draw(img)
    d.text((48, 36), title, font=F(B, 34), fill=TXT)
    d.text((48, 84), subtitle, font=F(S, 20), fill=MUT)
    return img, d


def ablation_chart(ablation, path):
    img, d = _canvas("AeroSignature Fusion — ablation",
                     "Synthetic aerial benchmark • bird false-alarm rate vs drone recall")
    labels = [("appearance", "Appearance only"), ("wingbeat", "+ Wingbeat"),
              ("jitter", "+ Micro-jitter"), ("physics", "+ Trajectory physics"),
              ("fusion", "FULL FUSION ✓")]
    for i, (key, label) in enumerate(labels):
        a = ablation[key]; y = 170 + i * 96
        d.text((48, y), label, font=F(B, 24), fill=GRN if key == "fusion" else TXT)
        # false-alarm bar (red) and recall bar (green)
        d.rounded_rectangle([420, y, 420 + int(560 * a["bird_false_alarm_rate"]), y + 26], 6, fill=RED)
        d.text((990, y), f"FAR {a['bird_false_alarm_rate']*100:.1f}%", font=F(S, 21), fill=RED)
        d.rounded_rectangle([420, y + 34, 420 + int(560 * a["drone_recall"]), y + 60], 6, fill=GRN)
        d.text((990, y + 34), f"Recall {a['drone_recall']*100:.1f}%", font=F(S, 21), fill=GRN)
    d.text((48, 668), "Appearance collapses at range; temporal/physical signatures separate birds from drones.",
           font=F(S, 20), fill=MUT)
    img.save(path)


def sensor_chart(sensor_ablation, path):
    img, d = _canvas("Multi-sensor fusion — early-decision ablation",
                     "2.0 s observation • camera vs camera+sensor vs full hybrid fusion (simulated feeds)")
    items = list(sensor_ablation.items())
    for i, (name, a) in enumerate(items):
        y = 158 + i * 78
        label = name.replace("_", " ").replace("camera+", "camera + ")
        d.text((48, y), label, font=F(B, 23),
               fill=GRN if name == "full_multisensor" else TXT)
        d.rounded_rectangle([460, y + 2, 460 + int(520 * a["accuracy"]), y + 30], 6,
                            fill=GRN if name == "full_multisensor" else BLU)
        d.text((1000, y), f"{a['accuracy']*100:.1f}% acc", font=F(S, 21), fill=TXT)
        d.text((1000, y + 28), f"FAR {a['bird_false_alarm_rate']*100:.1f}%", font=F(S, 19), fill=MUT)
    img.save(path)


def trajectory_map(scenarios, labelled, path):
    img, d = _canvas("Protected-zone tracks — Main Base",
                     "Green = classified DRONE (alert) • blue = bird filtered, no alert ✓")
    sc = next(s for s in scenarios if s.name == "protected_zone_approach")
    ox, oy, scale = 48, 140, 1.75
    for r, col, lab in [(175, YEL, "outer warning"), (120, (240, 140, 60), "inner alert"),
                        (85, RED, "critical")]:
        cx, cy = ox + 470 * scale, oy + 180 * scale * 0.72
        d.ellipse([cx - r * scale, cy - r * scale * 0.72,
                   cx + r * scale, cy + r * scale * 0.72], outline=col, width=2)
        d.text((cx - r * scale, cy - r * scale * 0.72 - 24), lab, font=F(S, 17), fill=col)
    from . import signature
    for kind, sig, name, track in labelled:
        if name != sc.name:
            continue
        col = GRN if signature.drone_score(sig, "fusion") >= 0.5 else BLU
        pts = [(ox + h[1] * scale, oy + h[2] * scale * 0.72) for h in track.history[::3]]
        if len(pts) > 1:
            d.line(pts, fill=col, width=3)
        d.ellipse([pts[-1][0] - 6, pts[-1][1] - 6, pts[-1][0] + 6, pts[-1][1] + 6], fill=col)
    img.save(path)


def architecture_diagram(path):
    img, d = _canvas("SkyShield AI — hybrid defense-wide architecture",
                     "One core, many sites, many missions • detection/alert only, human decides")
    boxes = [
        (48, 160, 300, 300, "SENSORS (hybrid)", ["Camera (visual)", "Thermal", "RF emissions",
                                                 "Acoustic", "Radar micro-Doppler"]),
        (348, 160, 620, 300, "CORE ENGINE", ["Detection (pixels)", "Kalman tracking",
                                             "AeroSignature Fusion", "Multi-sensor fusion",
                                             "Trajectory prediction"]),
        (668, 160, 940, 300, "DEFENSE MODULES", ["Counter-drone ✓", "Perimeter intrusion",
                                                 "Convoy protection", "Logistics inventory",
                                                 "Disaster mapping"]),
        (988, 160, 1232, 300, "COMMAND", ["Site operator", "Sector command", "HQ view",
                                          "Escalation ladder", "Audit log + API"]),
    ]
    for x0, y0, x1, y1, title, lines in boxes:
        d.rounded_rectangle([x0, y0, x1, y1], 14, fill=PANEL, outline=BLU, width=2)
        d.text((x0 + 20, y0 + 16), title, font=F(B, 21), fill=BLU)
        for i, line in enumerate(lines):
            d.text((x0 + 20, y0 + 58 + i * 34), "• " + line, font=F(S, 20), fill=TXT)
    for x in (300, 620, 940):
        d.text((x + 8, 215), "▶", font=F(B, 30), fill=GRN)
    d.rounded_rectangle([48, 350, 1232, 470], 14, fill=PANEL, outline=GRN, width=2)
    d.text((72, 370), "MULTI-SITE LAYERED DEFENSE", font=F(B, 24), fill=GRN)
    for i, site in enumerate(["Main Base", "Airfield", "Logistics Depot", "Border Post", "Bird Watch"]):
        x = 72 + i * 232
        d.rounded_rectangle([x, 416, x + 210, 452], 8, fill=(20, 50, 30), outline=GRN)
        d.text((x + 14, 424), site, font=F(S, 19), fill=TXT)
    d.text((72, 500), "Each site: outer warning → inner alert → critical zone, aggregated into one command view.",
           font=F(S, 21), fill=MUT)
    d.text((72, 545), "New sensors and modules plug into registries — no core rework.",
           font=F(S, 21), fill=MUT)
    d.text((72, 610), "Human decision required for any response. No weaponization / targeting / fire-control.",
           font=F(B, 22), fill=YEL)
    img.save(path)


def cli_output(lines, path):
    img = Image.new("RGB", (1280, 720), (12, 12, 12)); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1280, 40], fill=(45, 45, 45))
    d.text((18, 9), "PowerShell — python scripts/run_demo.py", font=F(S, 18), fill=TXT)
    for i, line in enumerate(lines[:24]):
        col = GRN if "✓" in line or "Completed" in line else TXT
        d.text((24, 62 + i * 27), line[:104], font=F(M, 19), fill=col)
    img.save(path)
