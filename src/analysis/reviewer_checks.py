"""
Five GP1 checks requested in review, computed with the paper's own pipeline.

All five reuse the paper's loader, window definitions and delta
(src/utils/trial_loader.py, src/analysis/preprocess.py,
src/analysis/window_summary.py).  Extra per-frame metrics are added at runtime
by wrapping the metric function; nothing in the paper's code or outputs/ is
changed.  Results go to outputs/reviewer_checks/.

1. Pass order (R1.1, R2.1): trend of delta and of the start-window level
   across successive passes within each robot session (Spearman), and lag-1
   correlation of detrended deltas between consecutive passes (permutation).
2. Exposure time (R1.4): delta against transect duration, per robot
   (Spearman) and pooled with a robot term (OLS).
3. Entropy at a common detection count (R2.3): spatial entropy (paper's 8 x 8
   grid) recomputed from random subsets of exactly n detections per frame,
   averaged over K subsets; frames with fewer than n detections are left out.
   The fraction of frames kept in each window is reported, since a drop in
   that fraction during passage would bias the rarefied value.
4. Start-window baseline (R2.4): delta_start = middle - start, next to the
   paper's delta = middle - (start + end) / 2.
5. Duplicate detections (R2.2): share of detections that sit within 2 px of a
   detection listed earlier in the same frame, by condition and window,
   and the paper's fish_count delta after removing them.

Conditions: turtle, auv, diver (as in the paper) and the paper's 20 control
windows (CONTROL_SEGMENTS, gap between sessions), added as a reference.

Usage:
    python -m src.analysis.reviewer_checks [--n-rare 5 8] [--k-rare 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import entropy as sp_entropy

from config.transects import (
    TURTLE_TRANSECTS, AUV_TRANSECTS, DIVER_TRANSECTS, CONTROL_SEGMENTS,
)
from src.utils import trial_loader
from src.utils.csv_utils import loc_cols
from src.analysis import preprocess
from src.analysis.window_summary import (
    assign_windows, compute_window_summaries, compute_transect_deltas,
)

OUT = Path(__file__).parent.parent.parent / "outputs" / "reviewer_checks"
CONDITIONS = ["turtle", "auv", "diver", "control"]
SEGMENTS = {"turtle": TURTLE_TRANSECTS, "auv": AUV_TRANSECTS,
            "diver": DIVER_TRANSECTS, "control": CONTROL_SEGMENTS}
PAPER_METRICS = list(preprocess.METRICS)
N_BINS, W, H = 8, 3840, 2160
DUP_RADIUS = 2.0


# ── Extra per-frame metrics ───────────────────────────────────────────────────

def _positions(df: pd.DataFrame) -> list[np.ndarray]:
    lc = loc_cols(df)
    xy = np.full((len(df), len(lc), 2), np.nan)
    for j, col in enumerate(lc):
        parsed = df[col].astype(str).str.extract(r"\(([^,]+),([^)]+)\)", expand=True)
        xy[:, j, 0] = pd.to_numeric(parsed[0], errors="coerce").values
        xy[:, j, 1] = pd.to_numeric(parsed[1], errors="coerce").values
    return [row[~np.isnan(row[:, 0])] for row in xy]


def _dup_mask(pts: np.ndarray) -> np.ndarray:
    """True for detections within DUP_RADIUS of an earlier detection in the frame."""
    dup = np.zeros(len(pts), dtype=bool)
    for i in range(1, len(pts)):
        d = np.hypot(*(pts[:i] - pts[i]).T)
        dup[i] = bool((d <= DUP_RADIUS).any())
    return dup


def _bins(pts: np.ndarray) -> np.ndarray:
    xs = np.clip(pts[:, 0] / W, 0, 1 - 1e-9)
    ys = np.clip(pts[:, 1] / H, 0, 1 - 1e-9)
    return (xs * N_BINS).astype(int) * N_BINS + (ys * N_BINS).astype(int)


def _entropy_from_bins(b: np.ndarray) -> float:
    c = np.bincount(b, minlength=N_BINS * N_BINS)
    c = c[c > 0]
    return float(sp_entropy(c / c.sum(), base=2))


def extra_metrics(df: pd.DataFrame, n_rare: list[int], k_rare: int,
                  rng: np.random.Generator) -> dict[str, np.ndarray]:
    pos = _positions(df)
    n = len(pos)
    count_dedup = np.zeros(n)
    dup_frac = np.full(n, np.nan)
    rare = {m: np.full(n, np.nan) for m in n_rare}
    keep = {m: np.zeros(n) for m in n_rare}
    for i, pts in enumerate(pos):
        if len(pts) == 0:
            continue
        dup = _dup_mask(pts)
        count_dedup[i] = (~dup).sum()
        dup_frac[i] = dup.mean()
        b = _bins(pts)
        for m in n_rare:
            if len(b) >= m:
                keep[m][i] = 1.0
                rare[m][i] = np.mean([_entropy_from_bins(rng.choice(b, m, replace=False))
                                      for _ in range(k_rare)])
    out = {"fish_count_dedup": count_dedup, "dup_frac": dup_frac}
    for m in n_rare:
        out[f"entropy_n{m}"] = rare[m]
        out[f"kept_n{m}"] = keep[m]
    return out


def install(n_rare: list[int], k_rare: int, seed: int = 0) -> list[str]:
    """Wrap the paper's metric function and register the control condition."""
    rng = np.random.default_rng(seed)
    original = trial_loader.compute_all_metrics_from_df

    def wrapped(df, signed_reef_map=None, shelter_pt=None, rolling_window=5):
        arrays = original(df, signed_reef_map=signed_reef_map,
                          shelter_pt=shelter_pt, rolling_window=rolling_window)
        for k, v in extra_metrics(df, n_rare, k_rare, rng).items():
            arrays[k] = (pd.Series(v).rolling(rolling_window, center=True, min_periods=1)
                         .mean().values)
        return arrays

    trial_loader.compute_all_metrics_from_df = wrapped
    trial_loader._ROBOT_CONFIG["control"] = (
        CONTROL_SEGMENTS, "GP1", 30, trial_loader._SHELTER_DEFAULT)
    extra = ["fish_count_dedup", "dup_frac"] + [f"{p}_n{m}" for m in n_rare
                                                for p in ("entropy", "kept")]
    preprocess.METRICS = PAPER_METRICS + extra
    preprocess.CONDITIONS = CONDITIONS
    return extra


# ── Helpers ───────────────────────────────────────────────────────────────────

def _order(tid: str) -> int:
    return int("".join(ch for ch in tid if ch.isdigit()) or 0)


def _duration(cond: str, tid: str) -> float:
    seg = next(s for s in SEGMENTS[cond] if s["id"] == tid)
    return float(sum(e - s for s, e in zip(seg["starts"], seg["ends"])))


def _one_sample(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    return (float(v.mean()), float(stats.ttest_1samp(v, 0).pvalue)) if len(v) > 1 else (np.nan, np.nan)


def _welch(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue) if len(a) > 1 and len(b) > 1 else np.nan


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    t = beta / np.sqrt(np.diag(cov))
    return beta, 2 * stats.t.sf(np.abs(t), dof)


# ── The five checks ───────────────────────────────────────────────────────────

def check_pass_order(d: pd.DataFrame, metrics: list[str], n_perm: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for cond in ("turtle", "auv"):
        for m in metrics:
            g = d[(d.condition == cond) & (d.metric_name == m)].copy()
            g = g.assign(k=g.transect_id.map(_order)).sort_values("k").dropna(
                subset=["delta_middle_vs_ends"])
            if len(g) < 5:
                continue
            k, y = g.k.to_numpy(float), g.delta_middle_vs_ends.to_numpy(float)
            rho_d, p_d = stats.spearmanr(k, y)
            rho_s, p_s = stats.spearmanr(k, g.start.to_numpy(float))
            res = y - np.polyval(np.polyfit(k, y, 1), k)
            r1 = np.corrcoef(res[:-1], res[1:])[0, 1]
            null = np.array([np.corrcoef(p[:-1], p[1:])[0, 1]
                             for p in (rng.permutation(res) for _ in range(n_perm))])
            p_r1 = (1 + np.sum(np.abs(null) >= abs(r1))) / (n_perm + 1)
            rows.append(dict(condition=cond, metric=m, n=len(g),
                             rho_delta_vs_pass=rho_d, p_delta_trend=p_d,
                             rho_start_vs_pass=rho_s, p_start_trend=p_s,
                             lag1_r_detrended=r1, p_lag1=p_r1))
    return pd.DataFrame(rows)


def check_duration(d: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for m in metrics:
        g = d[(d.metric_name == m) & d.condition.isin(["turtle", "auv"])].dropna(
            subset=["delta_middle_vs_ends"]).copy()
        g["dur"] = [_duration(c, t) for c, t in zip(g.condition, g.transect_id)]
        row = dict(metric=m)
        for cond in ("turtle", "auv"):
            h = g[g.condition == cond]
            rho, p = stats.spearmanr(h.dur, h.delta_middle_vs_ends)
            row.update({f"{cond}_dur_range_s": f"{h.dur.min():.0f}-{h.dur.max():.0f}",
                        f"{cond}_rho": rho, f"{cond}_p": p})
        X = np.column_stack([np.ones(len(g)), g.dur, (g.condition == "auv").astype(float)])
        beta, p = _ols(g.delta_middle_vs_ends.to_numpy(float), X)
        row.update(pooled_slope_per_10s=beta[1] * 10, pooled_p_duration=p[1],
                   pooled_auv_minus_turtle=beta[2], pooled_p_robot=p[2])
        rows.append(row)
    return pd.DataFrame(rows)


def _delta_table(d: pd.DataFrame, metrics: list[str], col: str, label: str) -> pd.DataFrame:
    rows = []
    for m in metrics:
        g = d[d.metric_name == m]
        v = {c: g.loc[g.condition == c, col].to_numpy(float) for c in CONDITIONS}
        row = dict(metric=m, statistic=label)
        for c in CONDITIONS:
            mean, p = _one_sample(v[c])
            row[f"{c}_mean"], row[f"{c}_p_vs0"] = mean, p
        row["p_auv_vs_turtle"] = _welch(v["auv"], v["turtle"])
        row["p_turtle_vs_control"] = _welch(v["turtle"], v["control"])
        row["p_auv_vs_control"] = _welch(v["auv"], v["control"])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-rare", type=int, nargs="+", default=[5, 8])
    p.add_argument("--k-rare", type=int, default=10)
    a = p.parse_args()

    extra = install(a.n_rare, a.k_rare)
    OUT.mkdir(parents=True, exist_ok=True)
    frames = preprocess.load_frame_metrics(CONDITIONS)
    frames["condition"] = frames["condition"].astype(str)
    frames["metric_name"] = frames["metric_name"].astype(str)
    w = assign_windows(frames)
    d = compute_transect_deltas(compute_window_summaries(w))
    d["delta_start_only"] = d["middle"] - d["start"]
    d.to_csv(OUT / "transect_deltas.csv", index=False)

    paper_and_entropy = PAPER_METRICS + [f"entropy_n{m}" for m in a.n_rare]

    t1 = check_pass_order(d, ["fish_count", "spatial_entropy", "vertical_position"])
    t2 = check_duration(d, ["fish_count", "spatial_entropy", "vertical_position"])
    t3 = _delta_table(d, ["spatial_entropy"] + [f"entropy_n{m}" for m in a.n_rare],
                      "delta_middle_vs_ends", "delta")
    kept = (w[w.metric_name.str.startswith("kept_n")]
            .groupby(["metric_name", "condition", "window"])["value"].mean()
            .unstack("window")[["start", "middle", "end"]].reset_index())
    t4 = pd.concat([_delta_table(d, PAPER_METRICS, "delta_middle_vs_ends", "delta (paper)"),
                    _delta_table(d, PAPER_METRICS, "delta_start_only", "middle - start")],
                   ignore_index=True)
    t5 = _delta_table(d, ["fish_count", "fish_count_dedup", "dup_frac"],
                      "delta_middle_vs_ends", "delta")
    dup_level = (w[w.metric_name == "dup_frac"].groupby(["condition", "window"])["value"]
                 .mean().unstack("window")[["start", "middle", "end"]].reset_index())

    tables = {"1_pass_order": t1, "2_duration": t2, "3_entropy_rarefied": t3,
              "3_frames_kept": kept, "4_start_baseline": t4, "5_duplicates": t5,
              "5_duplicate_share": dup_level}
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.3g}".format):
        for name, t in tables.items():
            t.to_csv(OUT / f"{name}.csv", index=False)
            print(f"\n== {name} ==\n{t.to_string(index=False)}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
