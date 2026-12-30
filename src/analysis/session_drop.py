"""
Session-level drop in fish counts at the first turtle pass (T1), recording 0534.

Plan: src/analysis/SESSION_FID_PLAN.md, section 1.  Descriptive only.

Times are on the GP1 clock (seconds since the start of GX070534, as in
session_timeline.py); GP4 frames are mapped with config/gp4_clock_lag.csv.
GP1: fish_count from data/GP1 (the paper's metric).  GP4: all_detections and
functional-group counts per frame from whole-chapter tracks and labels
(species_work/gp4_chapters, via period_controls_gp4.Counts).

Windows: pre = 10 min before T1; turtle session = T1 start to T17 end;
gap = T17 end to A1 start; AUV session = A1 start to A18 end.
Null for "is a step this large unusual": ratio of the mean over W after a
point to the mean over W before it, for every point on a 10 s grid whose two
windows fit inside the pre-session period (and, as a second reference, the
gap).  Overlapping points are not independent; the number of non-overlapping
2W blocks is reported.

    python -m src.analysis.session_drop
Writes results/session_drop/{step_table,group_shares,step_null}.csv and README.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT, ANNOTATED_VIDEO_DIR
from config.transects import TURTLE_TRANSECTS, AUV_TRANSECTS
from src.analysis.session_timeline import (FPS, GP1_CHAPTERS, chapter_offsets, read_counts)

OUT = PROJECT_ROOT / "results" / "session_drop"
GROUPS = ["nocturnal_sheltering", "roving_herbivore", "water_column_planktivore",
          "small_wrasse", "territorial_damselfish", "mesopredator",
          "mobile_invertivore", "butterfly_angelfish"]
OTHER = ["not_fish", "off_target", "unknown", "unassigned", "unlabelled"]
SPARSE = 0.05
GRID_S = 10


def lags() -> dict[str, float]:
    t = pd.read_csv(PROJECT_ROOT / "config" / "gp4_clock_lag.csv", comment="#")
    return dict(zip(t["gp1_video"], t["lag_s_gp4_minus_gp1"].astype(float)))


def per_second(cam: str, off: dict, lag: dict) -> pd.DataFrame:
    """Mean count per second of the GP1 clock, one column per metric."""
    parts = []
    if cam == "GP4":
        from src.analysis.period_controls_gp4 import Counts
        counts = Counts("chapters")
    for v1 in GP1_CHAPTERS:
        if cam == "GP1":
            csv = ANNOTATED_VIDEO_DIR / "GP1" / v1 / "fish_detections.csv"
            if not csv.exists():
                continue
            d = read_counts(csv).rename(columns={"fish_count": "fish_count"}).set_index("frame")
            t = off[v1] + d.index / FPS
        else:
            d = counts[v1.replace("534", "407")]
            t = off[v1] + d.index / FPS - lag[v1]
        d = d.assign(sec=np.floor(np.asarray(t)).astype(int))
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    g = d.groupby("sec")
    out = g.mean()
    out = out[g.size() >= 0.5 * FPS]          # keep seconds with >= half their frames
    return out


def span(seg: dict, off: dict) -> tuple[float, float]:
    return off[seg["videos"][0]] + seg["starts"][0], off[seg["videos"][-1]] + seg["ends"][-1]


def wmean(s: pd.Series, a: float, b: float) -> float:
    x = s[(s.index >= a) & (s.index < b)]
    return float(x.mean()) if len(x) else np.nan


def null_ratios(s: pd.Series, lo: float, hi: float, w: float) -> np.ndarray:
    pts = np.arange(lo + w, hi - w + 1e-9, GRID_S)
    return np.array([_ratio(wmean(s, p, p + w), wmean(s, p - w, p)) for p in pts])


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else np.nan


def main() -> None:
    off, lag = chapter_offsets(), lags()
    t1 = span(TURTLE_TRANSECTS[0], off)[0]
    t17 = span(TURTLE_TRANSECTS[-1], off)[1]
    a1, a18 = span(AUV_TRANSECTS[0], off)[0], span(AUV_TRANSECTS[-1], off)[1]
    windows = {"pre (10 min before T1)": (t1 - 600, t1), "turtle session": (t1, t17),
               "gap": (t17, a1), "AUV session": (a1, a18),
               "first 10 min after T1": (t1, t1 + 600)}
    data = {"GP1": per_second("GP1", off, lag), "GP4": per_second("GP4", off, lag)}
    pre_lo = {c: float(d.index.min()) for c, d in data.items()}

    steps, nulls = [], []
    for cam, d in data.items():
        metrics = ["fish_count"] if cam == "GP1" else \
            ["all_detections", "all_fish_like"] + GROUPS + OTHER
        for m in metrics:
            if m not in d:
                continue
            s = d[m]
            pre = wmean(s, *windows["pre (10 min before T1)"])
            for name, (a, b) in windows.items():
                mu = wmean(s, a, b)
                steps.append(dict(camera=cam, metric=m, window=name,
                                  start_min=a / 60, end_min=b / 60, mean=mu,
                                  diff_vs_pre=mu - pre, ratio_vs_pre=_ratio(mu, pre),
                                  sparse=pre < SPARSE))
            for w in (600, 300):
                obs = _ratio(wmean(s, t1, t1 + w), wmean(s, t1 - w, t1))
                for ref, (lo, hi) in {"pre-session": (pre_lo[cam], t1), "gap": (t17, a1)}.items():
                    r = null_ratios(s, lo, hi, w)
                    r = r[np.isfinite(r)]
                    nulls.append(dict(camera=cam, metric=m, window_s=w, reference=ref,
                                      period_min=(hi - lo) / 60, observed_ratio_at_T1=obs,
                                      n_grid_points=len(r),
                                      n_independent=int((hi - lo) // (2 * w)),
                                      null_min=r.min() if len(r) else np.nan,
                                      null_q05=np.quantile(r, 0.05) if len(r) else np.nan,
                                      null_median=np.median(r) if len(r) else np.nan,
                                      frac_at_or_below_obs=(r <= obs).mean() if len(r) else np.nan))
    steps, nulls = pd.DataFrame(steps), pd.DataFrame(nulls)

    g4 = steps[(steps.camera == "GP4") & (steps.window == "turtle session")].set_index("metric")
    total = g4.loc["all_detections", "diff_vs_pre"]
    shares = (g4.loc[GROUPS + [m for m in OTHER if m in g4.index], ["diff_vs_pre", "sparse"]]
              .assign(share_of_drop=lambda x: x["diff_vs_pre"] / total)
              .sort_values("diff_vs_pre"))
    pre_means = steps[(steps.camera == "GP4") & (steps.window == "pre (10 min before T1)")] \
        .set_index("metric")["mean"]
    shares.insert(0, "pre_mean", pre_means.reindex(shares.index))

    OUT.mkdir(parents=True, exist_ok=True)
    steps.to_csv(OUT / "step_table.csv", index=False)
    shares.reset_index().to_csv(OUT / "group_shares.csv", index=False)
    nulls.to_csv(OUT / "step_null.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"T1 at {t1 / 60:.1f} min, T17 end {t17 / 60:.1f}, A1 {a1 / 60:.1f}, A18 end {a18 / 60:.1f}; "
          f"pre-session from {pre_lo['GP1'] / 60:.1f} (GP1) / {pre_lo['GP4'] / 60:.1f} (GP4) min")
    print(steps[steps.metric.isin(["fish_count", "all_detections"])].round(3).to_string(index=False))
    print(shares.round(3).to_string())
    print(nulls[nulls.metric.isin(["fish_count", "all_detections"] + GROUPS)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
