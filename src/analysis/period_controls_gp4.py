"""
Repeated control draws on GoPro 4: robot transects vs clips from the three
no-robot periods of recording 0534, per functional group.

This is the GP4 counterpart of the --draws option in period_controls.py.
Clips are drawn exactly as there (same periods, same robot clip-length
distribution, same seeds, times on the GP1 clock) and mapped to GP4 with the
per-chapter lag in config/gp4_clock_lag.csv.  The per-frame counts and window
summary follow group_response.py: every frame of the buffered clip (30 s
buffers), progress 0..1 over the joined pieces, MEAN count in the start /
middle / end windows, delta = middle - (start + end) / 2; frames past the end
of a chapter's detection file are dropped.

Count sources (--source):
  detections  all_detections only: SAM3 detections per frame after removing
              duplicate masks (tracking.drop_duplicates), i.e. what
              group_response counts as all_detections.  Needs no labels.
  chapters    all_detections plus one count per functional group, from tracks
              linked over whole chapters (species_work/gp4_chapters, cut once
              with extract_crops) and their labels.  Any draw then reuses the
              same tracks and labels.

    python -m src.analysis.period_controls_gp4 --source detections --draws 200
    python -m src.analysis.period_controls_gp4 --source chapters --draws 200
Writes species_work/period_controls/gp4_<source>_{deltas_draw0,tests_draws,
tests_draws_summary}.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT
from config.transects import TURTLE_TRANSECTS, AUV_TRANSECTS, CONTROL_SEGMENTS
from src.analysis.period_controls import PERIODS, clip_len, draw_clips, gp4_group_tests

CSV_FPS = 29.97
BUFFER_S = 30.0
DET_DIR = PROJECT_ROOT / "data" / "GP4"
CHAPTERS = PROJECT_ROOT / "species_work" / "gp4_chapters"
OUT = PROJECT_ROOT / "species_work" / "period_controls"
CACHE = OUT / "gp4_cache"
WINDOWS = {"start": (0.0, 0.25), "middle": (0.375, 0.625), "end": (0.75, 1.0)}
NON_FISH = {"not_fish", "off_target"}


def lags() -> dict[str, float]:
    t = pd.read_csv(PROJECT_ROOT / "config" / "gp4_clock_lag.csv", comment="#")
    return dict(zip(t["gp1_video"], t["lag_s_gp4_minus_gp1"].astype(float)))


def gp4(v: str) -> str:
    return v.replace("534", "407")


def detection_counts(video: str) -> pd.DataFrame:
    """all_detections per frame (duplicates removed), cached as parquet-free csv."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{video}_all_detections.csv"
    if f.exists():
        return pd.read_csv(f, index_col="frame")
    from src.species.tracking import read_detections, drop_duplicates
    raw = pd.read_csv(DET_DIR / video / "fish_detections.csv", usecols=["frame_ID"])
    frames = raw["frame_ID"].str[6:].astype(int)
    d = drop_duplicates(read_detections(DET_DIR / video / "fish_detections.csv"))
    c = d.groupby("frame").size().reindex(range(frames.max() + 1), fill_value=0)
    out = c.rename("all_detections").to_frame()
    out.index.name = "frame"
    out.to_csv(f)
    return out


def chapter_counts(video: str, t2g: pd.Series) -> pd.DataFrame:
    """Per-frame counts by group from whole-chapter tracks."""
    tr = pd.read_csv(CHAPTERS / "tracks" / f"ch_{video.replace('407', '534')}_0.csv",
                     usecols=["track", "frame"])
    last = int(pd.read_csv(DET_DIR / video / "fish_detections.csv", usecols=["frame_ID"])
               ["frame_ID"].str[6:].astype(int).max())
    tr["group"] = tr["track"].map(t2g).fillna("unlabelled")
    idx = pd.RangeIndex(last + 1, name="frame")
    out = pd.DataFrame(index=idx)
    out["all_detections"] = tr.groupby("frame").size().reindex(idx, fill_value=0)
    out["all_fish_like"] = tr[~tr["group"].isin(NON_FISH)].groupby("frame").size() \
        .reindex(idx, fill_value=0)
    wide = tr.groupby(["frame", "group"]).size().unstack(fill_value=0).reindex(idx, fill_value=0)
    return out.join(wide).fillna(0)


class Counts:
    def __init__(self, source: str):
        self.source, self._c = source, {}
        self.t2g = None
        if source == "chapters":
            tl = pd.read_csv(CHAPTERS / "labels" / "track_labels.csv")
            self.t2g = tl.set_index("track")["group"]

    def __getitem__(self, video: str) -> pd.DataFrame:
        if video not in self._c:
            self._c[video] = (detection_counts(video) if self.source == "detections"
                              else chapter_counts(video, self.t2g))
        return self._c[video]

    def metrics(self) -> list[str]:
        cols = set()
        for v in self._c.values():
            cols |= set(v.columns)
        return sorted(cols)


def clip_delta(seg: dict, counts: Counts, lag: dict[str, float]) -> dict:
    """Window means and delta per metric for one clip (GP1 times)."""
    parts = []
    n = len(seg["videos"])
    for k, (v, s, e) in enumerate(zip(seg["videos"], seg["starts"], seg["ends"])):
        t0 = max(0.0, s + lag[v] - (BUFFER_S if k == 0 else 0.0))
        t1 = e + lag[v] + (BUFFER_S if k == n - 1 else 0.0)
        c = counts[gp4(v)]
        f = np.arange(int(t0 * CSV_FPS), min(int(t1 * CSV_FPS), c.index.max()) + 1)
        parts.append(c.reindex(f, fill_value=0))
    y = pd.concat(parts, ignore_index=True)
    prog = np.arange(len(y)) / (len(y) - 1)
    w = {name: y[(prog >= lo) & (prog <= hi)].mean() for name, (lo, hi) in WINDOWS.items()}
    w = pd.DataFrame(w)
    w["delta_middle_vs_ends"] = w["middle"] - 0.5 * (w["start"] + w["end"])
    return w.rename_axis("metric_name").reset_index()


def clip_table(segs_by_cond: dict, counts: Counts, lag) -> pd.DataFrame:
    rows = []
    for cond, segs in segs_by_cond.items():
        for s in segs:
            rows.append(clip_delta(s, counts, lag).assign(transect_id=s["id"], condition=cond))
    d = pd.concat(rows, ignore_index=True)
    return d.fillna({"start": 0, "middle": 0, "end": 0, "delta_middle_vs_ends": 0})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["detections", "chapters"], required=True)
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args(argv)

    lag = lags()
    counts = Counts(a.source)
    lengths = [clip_len(s) for s in TURTLE_TRANSECTS + AUV_TRANSECTS]
    robots = clip_table({"turtle": TURTLE_TRANSECTS, "auv": AUV_TRANSECTS,
                         "control": CONTROL_SEGMENTS}, counts, lag)
    allt = []
    for seed in range(a.draws):
        rng = np.random.default_rng(seed)
        clips = {per: draw_clips(per, lengths, rng) for per in PERIODS}
        d = pd.concat([robots, clip_table(clips, counts, lag)], ignore_index=True)
        if seed == 0:
            d.to_csv(OUT / f"gp4_{a.source}_deltas_draw0.csv", index=False)
        t = gp4_group_tests(d)
        t["seed"] = seed
        allt.append(t)
        if seed % 20 == 0:
            print(f"draw {seed}", flush=True)
    allt = pd.concat(allt, ignore_index=True)
    allt.to_csv(OUT / f"gp4_{a.source}_tests_draws.csv", index=False)
    g = (allt.groupby(["group", "robot", "period"])
         .agg(n_period_median=("n_period", "median"),
              mean_delta_robot=("mean_delta_robot", "first"),
              mean_delta_period_median=("mean_delta_period", "median"),
              p_mw_median=("p_mannwhitney_rel", "median"),
              frac_p_mw_lt05=("p_mannwhitney_rel", lambda x: (x < 0.05).mean()),
              p_fisher_median=("p_fisher_sign", "median"),
              frac_p_fisher_lt05=("p_fisher_sign", lambda x: (x < 0.05).mean()))
         .reset_index())
    g.to_csv(OUT / f"gp4_{a.source}_tests_draws_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(g.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
