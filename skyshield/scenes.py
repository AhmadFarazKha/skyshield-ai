"""Synthetic aerial-scene generator for SkyShield AI.

Honest scope: this is a *programmatically generated synthetic benchmark*.
Sky gradients, static cloud clutter and tiny aerial sprites are rendered
with physically-modelled motion so the detection / tracking / signature
pipeline processes real pixels end to end. It is NOT real camera footage
and makes no claim about real-world military performance. The real-data
path (Anti-UAV / VisDrone style datasets, YOLO/RF-DETR detector swap-in)
is documented in the README.

Motion physics encoded in the sprites
--------------------------------------
Birds   : smooth energy-efficient arcs, near-constant airspeed, periodic
          wingbeat oscillation of apparent size (1.8-5.5 Hz) with glide
          phases where the oscillation fades, gentle vertical bob.
Drones  : waypoint flight with true hover segments (near-zero velocity),
          abrupt stops, lateral translation, constant apparent size and
          high-frequency positional micro-jitter from rotor stabilisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

W, H, FPS = 640, 360, 20
ZONE_CENTER, ZONE_RADIUS = (470.0, 180.0), 85.0


@dataclass
class AerialObject:
    oid: int
    kind: str                      # "drone" | "bird"
    positions: np.ndarray          # (T, 2) float, NaN when absent
    sizes: np.ndarray              # (T,) apparent size in px
    wingbeat_hz: float = 0.0


@dataclass
class Scenario:
    name: str
    frames: np.ndarray             # (T, H, W) uint8 grayscale
    objects: list = field(default_factory=list)
    zone_center: tuple = ZONE_CENTER
    zone_radius: float = ZONE_RADIUS


def _bird_track(rng, T, start, vel, size, turn=0.0):
    t = np.arange(T) / FPS
    heading = math.atan2(vel[1], vel[0]) + turn * np.sin(2 * np.pi * 0.05 * t)
    speed = math.hypot(*vel) * (1 + 0.05 * np.sin(2 * np.pi * 0.11 * t))
    vx, vy = speed * np.cos(heading), speed * np.sin(heading)
    x = start[0] + np.cumsum(vx) / FPS
    y = start[1] + np.cumsum(vy) / FPS + 2.2 * np.sin(2 * np.pi * 0.45 * t)
    wb = rng.uniform(1.8, 5.5)
    # Wingbeat apparent-size oscillation with glide phases (amplitude gated
    # by a slow envelope): the physical signature AeroSignature exploits.
    envelope = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.13 * t + rng.uniform(0, 6)))
    sizes = size * (1 + 0.34 * envelope * np.sin(2 * np.pi * wb * t))
    return np.stack([x, y], 1), sizes, wb


def _drone_track(rng, T, waypoints, size, speed=46.0, hover_s=(1.2, 2.6)):
    """Waypoint flight: accelerate, cruise, abrupt stop, hover, repeat."""
    pos = np.zeros((T, 2)); cur = np.array(waypoints[0], float)
    wi, state, timer = 1, "fly", 0
    vel = np.zeros(2)
    for i in range(T):
        if state == "fly":
            target = np.array(waypoints[wi % len(waypoints)], float)
            d = target - cur; dist = np.hypot(*d)
            if dist < 4:
                state, timer = "hover", int(rng.uniform(*hover_s) * FPS)
                vel[:] = 0
            else:
                desired = d / dist * speed
                vel += np.clip(desired - vel, -3.2, 3.2)   # snappy accel
                cur = cur + vel / FPS
        else:
            timer -= 1
            if timer <= 0:
                wi += 1; state = "fly"
        pos[i] = cur
    t = np.arange(T) / FPS
    # Rotor-stabilisation micro-jitter: small, high frequency, always on.
    jitter = np.stack([0.55 * np.sin(2 * np.pi * 7.3 * t + 1.0),
                       0.55 * np.sin(2 * np.pi * 8.1 * t)], 1)
    sizes = size * (1 + 0.03 * np.sin(2 * np.pi * 0.3 * t))
    return pos + jitter, sizes, 0.0


def _background(rng):
    grad = np.linspace(205, 150, H, dtype=np.float32)[:, None]
    img = np.repeat(grad, W, axis=1)
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(26):                       # static cloud clutter
        cx, cy = rng.uniform(0, W), rng.uniform(0, H * 0.75)
        rx, ry = rng.uniform(35, 110), rng.uniform(10, 30)
        img += rng.uniform(8, 26) * np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    img[int(H * 0.88):, :] -= 55              # ground band / rooftops
    for _ in range(14):                       # towers / masts clutter
        x = int(rng.uniform(0, W)); h = int(rng.uniform(18, 55))
        img[int(H * 0.88) - h:int(H * 0.88), x:x + 3] -= 60
    return np.clip(img, 0, 255)


def _render(bg, objects, rng, noise=2.2):
    T = len(objects[0].positions)
    frames = np.empty((T, H, W), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for i in range(T):
        img = bg + rng.normal(0, noise, (H, W))
        for o in objects:
            x, y = o.positions[i]; s = max(o.sizes[i], 1.5)
            if not (0 <= x < W and 0 <= y < H):
                continue
            r = int(s * 2.2) + 2
            x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 1)
            y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 1)
            sub_y, sub_x = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
            # Dark body; birds stretch horizontally while flapping.
            sx = s * (1.5 if o.kind == "bird" else 1.0); sy = s * 0.62
            blob = np.exp(-(((sub_x - x) / sx) ** 2 + ((sub_y - y) / sy) ** 2))
            img[y0:y1, x0:x1] -= 118 * blob
        frames[i] = np.clip(img, 0, 255)
    return frames


def build_scenarios(seed=7, T=220):
    """Five scenarios, 46 labelled objects (18 drones, 28 birds)."""
    rng = np.random.default_rng(seed)
    specs = []

    # 1 — protected-zone approach: 2 drones inbound, 3 birds crossing
    objs = []
    for k, wp in enumerate([[(60, 90), (300, 140), (455, 175), (520, 210)],
                            [(40, 300), (260, 250), (440, 205), (560, 150)]]):
        p, s, wb = _drone_track(rng, T, wp, rng.uniform(4.6, 6.4))
        objs.append(AerialObject(len(objs), "drone", p, s, wb))
    for k in range(3):
        p, s, wb = _bird_track(rng, T, (rng.uniform(0, 120), rng.uniform(50, 300)),
                               (rng.uniform(26, 40), rng.uniform(-6, 6)),
                               rng.uniform(3.8, 6.2), turn=0.25)
        objs.append(AerialObject(len(objs), "bird", p, s, wb))
    specs.append(("protected_zone_approach", objs))

    # 2 — bird flock crossing, no drones (false-alarm stress test)
    objs = []
    for k in range(9):
        p, s, wb = _bird_track(rng, T, (rng.uniform(-40, 160), rng.uniform(40, 320)),
                               (rng.uniform(24, 42), rng.uniform(-8, 8)),
                               rng.uniform(3.6, 6.4), turn=0.35)
        objs.append(AerialObject(len(objs), "bird", p, s, wb))
    specs.append(("bird_flock_crossing", objs))

    # 3 — mixed traffic: 5 drones, 6 birds
    objs = []
    for k in range(5):
        wp = [(rng.uniform(30, 200), rng.uniform(40, 320)),
              (rng.uniform(250, 450), rng.uniform(40, 320)),
              (rng.uniform(450, 610), rng.uniform(40, 320))]
        p, s, wb = _drone_track(rng, T, wp, rng.uniform(4.2, 6.6),
                                speed=rng.uniform(38, 58))
        objs.append(AerialObject(len(objs), "drone", p, s, wb))
    for k in range(6):
        p, s, wb = _bird_track(rng, T, (rng.uniform(0, 200), rng.uniform(40, 320)),
                               (rng.uniform(24, 44), rng.uniform(-9, 9)),
                               rng.uniform(3.6, 6.4), turn=0.3)
        objs.append(AerialObject(len(objs), "bird", p, s, wb))
    specs.append(("mixed_traffic", objs))

    # 4 — distant tiny objects (2.6-4.2 px): appearance nearly identical
    objs = []
    for k in range(6):
        wp = [(rng.uniform(30, 220), rng.uniform(40, 300)),
              (rng.uniform(300, 500), rng.uniform(40, 300)),
              (rng.uniform(480, 615), rng.uniform(40, 300))]
        p, s, wb = _drone_track(rng, T, wp, rng.uniform(2.8, 4.2),
                                speed=rng.uniform(30, 46))
        objs.append(AerialObject(len(objs), "drone", p, s, wb))
    for k in range(6):
        p, s, wb = _bird_track(rng, T, (rng.uniform(0, 200), rng.uniform(40, 320)),
                               (rng.uniform(22, 38), rng.uniform(-7, 7)),
                               rng.uniform(2.6, 4.4), turn=0.3)
        objs.append(AerialObject(len(objs), "bird", p, s, wb))
    specs.append(("distant_tiny_objects", objs))

    # 5 — cloud clutter + hovering drones near zone edge, 4 birds
    objs = []
    for k in range(5):
        wp = [(rng.uniform(80, 300), rng.uniform(60, 300)),
              (rng.uniform(330, 470), rng.uniform(90, 280)),
              (rng.uniform(120, 320), rng.uniform(60, 300))]
        p, s, wb = _drone_track(rng, T, wp, rng.uniform(4.4, 6.8),
                                speed=rng.uniform(36, 54), hover_s=(2.0, 3.6))
        objs.append(AerialObject(len(objs), "drone", p, s, wb))
    for k in range(4):
        p, s, wb = _bird_track(rng, T, (rng.uniform(0, 160), rng.uniform(50, 310)),
                               (rng.uniform(26, 42), rng.uniform(-8, 8)),
                               rng.uniform(3.8, 6.2), turn=0.3)
        objs.append(AerialObject(len(objs), "bird", p, s, wb))
    specs.append(("cloud_clutter_hover", objs))

    scenarios = []
    for name, objs in specs:
        bg = _background(rng)
        frames = _render(bg, objs, rng)
        scenarios.append(Scenario(name, frames, objs))
    return scenarios
