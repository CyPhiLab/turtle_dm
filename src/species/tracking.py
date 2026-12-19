"""
Detection parsing, duplicate removal and simple centroid tracking.

The SAM3 detection CSVs store, per frame, a list of fish centroids and mask
areas (no boxes, no identities).  Classifying every detection in every frame
would be wasteful, so detections are linked into short tracks and each track is
labelled once from a few of its frames.  The tracker is deliberately simple
(frame-to-frame Hungarian matching on centroid distance with a small gap
allowance).  Identity swaps inside dense schools are expected; they only mean
that some tracks mix two fish, which the per-crop labels make visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

_DET_RE = re.compile(r'"\(([^,]+),([^)]+)\)",(\d+)')


def read_detections(csv_path: Path | str) -> pd.DataFrame:
    """
    Parse a fish_detections.csv into long format.

    Returns one row per detection with columns
    ``frame, det, x, y, area`` (pixel units of the full-resolution frame).
    """
    rows = []
    with open(csv_path) as fh:
        next(fh)  # header
        for line in fh:
            frame_id = line.split(",", 1)[0]
            m = re.search(r"(\d+)", frame_id)
            if m is None:
                continue
            frame = int(m.group(1))
            for det, (x, y, a) in enumerate(_DET_RE.findall(line)):
                rows.append((frame, det, float(x), float(y), int(a)))
    return pd.DataFrame(rows, columns=["frame", "det", "x", "y", "area"])


def drop_duplicates(dets: pd.DataFrame, radius_px: float = 2.0) -> pd.DataFrame:
    """
    Remove same-frame detections whose centroids lie within *radius_px* of a
    larger detection.  SAM3 sometimes returns several overlapping masks for one
    fish (about 5% of GP1 detections share an exact centroid).
    """
    keep = []
    for _, g in dets.groupby("frame", sort=False):
        g = g.sort_values("area", ascending=False)
        xy = g[["x", "y"]].to_numpy()
        taken = np.zeros(len(g), dtype=bool)
        for i in range(len(g)):
            if taken[i]:
                continue
            keep.append(g.index[i])
            d = np.hypot(*(xy[i + 1:] - xy[i]).T)
            taken[i + 1:] |= d <= radius_px
    return dets.loc[sorted(keep)].reset_index(drop=True)


@dataclass
class _Track:
    tid: int
    last_frame: int
    last_xy: np.ndarray
    rows: list = field(default_factory=list)


def link_tracks(
    dets: pd.DataFrame,
    max_link_px: float = 60.0,
    max_gap: int = 3,
) -> pd.DataFrame:
    """
    Assign a ``track`` id to every detection.

    Detections in consecutive frames are matched with the Hungarian algorithm on
    centroid distance.  A track survives up to *max_gap* frames without a match.
    *max_link_px* is the largest allowed jump between matched detections, scaled
    by the number of frames since the track was last seen.
    """
    dets = dets.sort_values(["frame", "det"]).reset_index(drop=True)
    track_col = np.full(len(dets), -1, dtype=int)
    active: list[_Track] = []
    next_id = 0

    for frame, g in dets.groupby("frame", sort=True):
        active = [t for t in active if frame - t.last_frame <= max_gap + 1]
        idx = g.index.to_numpy()
        xy = g[["x", "y"]].to_numpy()
        matched_det = np.zeros(len(g), dtype=bool)

        if active and len(g):
            prev = np.stack([t.last_xy for t in active])
            gaps = np.array([frame - t.last_frame for t in active], dtype=float)
            cost = np.hypot(prev[:, None, 0] - xy[None, :, 0],
                            prev[:, None, 1] - xy[None, :, 1])
            limit = (max_link_px * gaps)[:, None]
            big = 1e9
            cost = np.where(cost <= limit, cost, big)
            r, c = linear_sum_assignment(cost)
            for ti, di in zip(r, c):
                if cost[ti, di] >= big:
                    continue
                t = active[ti]
                t.last_frame, t.last_xy = frame, xy[di]
                track_col[idx[di]] = t.tid
                matched_det[di] = True

        for di in np.flatnonzero(~matched_det):
            active.append(_Track(next_id, frame, xy[di]))
            track_col[idx[di]] = next_id
            next_id += 1

    out = dets.copy()
    out["track"] = track_col
    return out


def select_crop_frames(
    tracked: pd.DataFrame,
    min_track_len: int = 5,
    crops_per_track: int = 3,
    min_spacing: int = 10,
) -> pd.DataFrame:
    """
    Pick up to *crops_per_track* detections per track for labelling.

    Prefers the largest masks (closest, clearest view) and keeps the chosen
    frames at least *min_spacing* frames apart so the crops show different
    poses.  Tracks shorter than *min_track_len* frames are skipped.
    """
    chosen = []
    for _, g in tracked.groupby("track", sort=False):
        if len(g) < min_track_len:
            continue
        picked_frames: list[int] = []
        for i, row in g.sort_values("area", ascending=False).iterrows():
            if all(abs(row.frame - f) >= min_spacing for f in picked_frames):
                chosen.append(i)
                picked_frames.append(row.frame)
                if len(picked_frames) == crops_per_track:
                    break
    return tracked.loc[chosen]
