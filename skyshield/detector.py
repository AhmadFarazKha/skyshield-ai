"""Pixel-level candidate detection: temporal-median background estimation,
background subtraction and connected-component blob extraction.

This layer processes actual rendered pixels — it never reads ground truth.
A production swap-in (YOLO26 / RF-DETR small-object head) would replace
`detect_frame` while keeping the same output contract.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Detection:
    frame: int
    x: float
    y: float
    area: float          # apparent blob area in px (wingbeat signal source)
    peak: float          # max background-subtraction response


def estimate_background(frames: np.ndarray, stride: int = 11) -> np.ndarray:
    """Temporal median over sampled frames: moving sprites vanish, static
    sky/cloud/ground clutter remains."""
    return np.median(frames[::stride].astype(np.float32), axis=0)


def detect_frame(frame: np.ndarray, background: np.ndarray, frame_idx: int,
                 threshold: float = 34.0, min_area: int = 4,
                 max_area: int = 260) -> list:
    diff = background - frame.astype(np.float32)   # dark objects on sky
    mask = diff > threshold
    if not mask.any():
        return []
    labels, n = ndimage.label(mask)
    out = []
    for lab in range(1, n + 1):
        ys, xs = np.where(labels == lab)
        area = len(xs)
        if area < min_area or area > max_area:
            continue
        w = diff[ys, xs]
        out.append(Detection(frame_idx,
                             float(np.average(xs, weights=w)),
                             float(np.average(ys, weights=w)),
                             float(area), float(w.max())))
    return out


def detect_scenario(frames: np.ndarray) -> list:
    bg = estimate_background(frames)
    return [detect_frame(frames[i], bg, i) for i in range(len(frames))]


def score_detections(per_frame_dets, objects, gate: float = 14.0):
    """Precision/recall of detections vs ground-truth positions."""
    tp = fp = fn = 0
    for i, dets in enumerate(per_frame_dets):
        gt = [(o.positions[i][0], o.positions[i][1]) for o in objects
              if 0 <= o.positions[i][0] < 640 and 0 <= o.positions[i][1] < 360]
        used = set()
        for d in dets:
            best, best_j = gate, -1
            for j, (gx, gy) in enumerate(gt):
                if j in used:
                    continue
                dist = np.hypot(d.x - gx, d.y - gy)
                if dist < best:
                    best, best_j = dist, j
            if best_j >= 0:
                tp += 1; used.add(best_j)
            else:
                fp += 1
        fn += len(gt) - len(used)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9)}
