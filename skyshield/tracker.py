"""Kalman-filter multi-object tracker (constant-velocity model).

Greedy gated association on Mahalanobis-style predicted distance, track
birth/death with a coast window. Identity continuity is measured against
ground truth in evaluate.py (ID switches counted, never hidden).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class KalmanCV:
    """State [x, y, vx, vy], dt = 1 frame."""

    def __init__(self, x, y):
        self.x = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([4.0, 4.0, 25.0, 25.0])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                           [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.Q = np.diag([0.6, 0.6, 1.8, 1.8])
        self.R = np.diag([1.6, 1.6])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]

    def update(self, z):
        z = np.asarray(z, float)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2]


@dataclass
class Track:
    tid: int
    kf: KalmanCV
    history: list = field(default_factory=list)   # (frame, x, y, area)
    missed: int = 0
    alive: bool = True

    @property
    def pos(self):
        return self.kf.x[:2]

    @property
    def vel(self):
        return self.kf.x[2:]


class MultiTracker:
    def __init__(self, gate: float = 26.0, max_missed: int = 8):
        self.gate, self.max_missed = gate, max_missed
        self.tracks: list = []
        self._next = 0

    def step(self, frame_idx: int, detections: list) -> list:
        live = [t for t in self.tracks if t.alive]
        for t in live:
            t.kf.predict()
        pairs = []
        for t in live:
            for j, d in enumerate(detections):
                dist = float(np.hypot(t.pos[0] - d.x, t.pos[1] - d.y))
                if dist < self.gate:
                    pairs.append((dist, t.tid, j))
        pairs.sort()
        used_t, used_d = set(), set()
        by_id = {t.tid: t for t in live}
        for dist, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j)
            t, d = by_id[tid], detections[j]
            t.kf.update([d.x, d.y])
            t.history.append((frame_idx, d.x, d.y, d.area))
            t.missed = 0
        for t in live:
            if t.tid not in used_t:
                t.missed += 1
                if t.missed > self.max_missed:
                    t.alive = False
        for j, d in enumerate(detections):
            if j not in used_d:
                t = Track(self._next, KalmanCV(d.x, d.y))
                self._next += 1
                t.history.append((frame_idx, d.x, d.y, d.area))
                self.tracks.append(t)
        return [t for t in self.tracks if t.alive]

    def finished_tracks(self, min_len: int = 40) -> list:
        return [t for t in self.tracks if len(t.history) >= min_len]
