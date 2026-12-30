"""
Revised FID analysis: each pass normalised by its own pre-entry level.

Plan: src/analysis/SESSION_FID_PLAN.md, section 3.  The paper's FID code
(src/analysis/fid_model.py, src/paper_figures.py) is not changed; its
logistic and x_FID formula are imported.

Per pass (paper loader: 30 fps convention, 1 s rolling mean, buffers 30 s for
turtle and AUV, 40 s for the diver):
    pre-entry level  = mean over [start - buffer, start - 5 s]
    normalised value = value / pre-entry level
    x                = seconds relative to the reference time (transect
                       midpoint), kept for -60 <= x <= 0
Pooled fit per robot and set: L0 fixed at 1, Ld = mean of points with
x > -0.5 s, k and x0 by least squares, x_FID at alpha = 0.9 of L0.
95% intervals: 2,000 bootstrap resamples of passes (not frames).
Onset: seconds from entry until the normalised count first falls below 0.9
and stays there for at least 2 s; turtle vs AUV by Mann-Whitney with
no-onset passes ranked last.

x_FID and onset are in seconds.  The robots' speeds are unknown, so equal
seconds do not mean equal distances.

    python -m src.analysis.fid_revised [--draws 2000]
Writes results/fid_revised/{fits,onset,onset_test,pre_entry}.csv.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

from config.paths import PROJECT_ROOT
from config.transects import TURTLE_TRANSECTS, AUV_TRANSECTS, DIVER_TRANSECTS
from src.analysis.fid_model import FID_ALPHA, fid_logistic, compute_x_fid
from src.utils import trial_loader

OUT = PROJECT_ROOT / "results" / "fid_revised"
FPS = 30
X_MIN, X_MAX = -60.0, 0.0
LD_LO = -0.5
PRE_EXCLUDE_S = 5.0
ONSET_LEVEL, ONSET_HOLD_S = 0.9, 2.0
LONG_S = 80.0
METRICS = ["fish_count", "spatial_entropy"]
SEGS = {"turtle": TURTLE_TRANSECTS, "auv": AUV_TRANSECTS, "diver": DIVER_TRANSECTS}


def duration(robot: str, tid: str) -> float:
    s = next(s for s in SEGS[robot] if s["id"] == tid)
    return float(sum(e - a for a, e in zip(s["starts"], s["ends"])))


def prepare(robot: str, metric: str) -> tuple[list[dict], list[dict]]:
    """Normalised series per pass, plus pre-entry levels."""
    buffer_s = trial_loader._ROBOT_CONFIG[robot][2]
    passes, pre = [], []
    for t in trial_loader.load_trials(robot):
        arr = t["arrays"].get(metric)
        if arr is None:
            continue
        f = np.asarray(t["frames"], float)
        start, end = t["dist_frame"], t["end_frame"]
        sel = (f >= start - buffer_s * FPS) & (f <= start - PRE_EXCLUDE_S * FPS) & np.isfinite(arr)
        level = float(np.mean(arr[sel])) if sel.any() else np.nan
        dur = duration(robot, t["trial_id"])
        pre.append(dict(robot=robot, metric=metric, pass_id=t["trial_id"], duration_s=dur,
                        pre_entry_level=level, pre_entry_frames=int(sel.sum())))
        if not np.isfinite(level) or level <= 0:
            continue
        passes.append(dict(id=t["trial_id"], duration=dur, frames=f, y=arr / level,
                           start=start, end=end, mid=(start + end) / 2))
    return passes, pre


def points(passes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for p in passes:
        x = (p["frames"] - p["mid"]) / FPS
        ok = (x >= X_MIN) & (x <= X_MAX) & np.isfinite(p["y"])
        xs.append(x[ok])
        ys.append(p["y"][ok])
    return (np.concatenate(xs), np.concatenate(ys)) if xs else (np.array([]), np.array([]))


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    near = y[x > LD_LO]
    if len(near) < 3 or len(x) < 10:
        return dict(Ld=np.nan, k=np.nan, x0=np.nan, x_fid=np.nan, status="too few points")
    Ld = float(near.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            (k, x0), _ = curve_fit(lambda xx, k, x0: fid_logistic(xx, k, x0, 1.0, Ld),
                                   x, y, p0=[-0.2, -20.0], maxfev=5000)
        except Exception:
            return dict(Ld=Ld, k=np.nan, x0=np.nan, x_fid=np.nan, status="fit failed")
    xf, status = compute_x_fid(1.0, Ld, float(k), float(x0), alpha=FID_ALPHA)
    return dict(Ld=Ld, k=float(k), x0=float(x0), x_fid=xf if xf is not None else np.nan,
                status=status)


def onset(p: dict) -> float:
    """Seconds from entry to the first point after which y < 0.9 for >= 2 s."""
    f, y = p["frames"], p["y"]
    idx = np.flatnonzero(f >= p["start"])
    hold = int(ONSET_HOLD_S * FPS)
    below = (y < ONSET_LEVEL) & np.isfinite(y)
    run = 0
    for i in idx:                       # frames are consecutive within the clip
        run = run + 1 if below[i] else 0
        if run >= hold:
            return float((f[i - hold + 1] - p["start"]) / FPS)
    return np.inf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--onset-only", action="store_true",
                    help="recompute onset tables only (no fits)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)

    fits, pres, onsets = [], [], []
    for metric in METRICS:
        for robot in ("turtle", "auv", "diver"):
            passes, pre = prepare(robot, metric)
            pres += pre
            sets = {"all passes": passes}
            if robot in ("turtle", "auv"):
                sets["passes <= 80 s"] = [p for p in passes if p["duration"] <= LONG_S]
            if robot == "turtle":
                sets["passes > 80 s"] = [p for p in passes if p["duration"] > LONG_S]
            for name, ps in sets.items():
                if not ps or a.onset_only:
                    continue
                obs = fit(*points(ps))
                boot = []
                for _ in range(a.draws):
                    pick = [ps[i] for i in rng.integers(0, len(ps), len(ps))]
                    boot.append(fit(*points(pick)))
                bx = np.array([b["x_fid"] for b in boot])
                bl = np.array([b["Ld"] for b in boot])
                ok = np.isfinite(bx)
                fits.append(dict(metric=metric, robot=robot, set=name, n_passes=len(ps),
                                 passes=" ".join(p["id"] for p in ps), **obs,
                                 x_fid_s_before_ref=-obs["x_fid"],
                                 x_fid_ci_low=-np.quantile(bx[ok], 0.975) if ok.any() else np.nan,
                                 x_fid_ci_high=-np.quantile(bx[ok], 0.025) if ok.any() else np.nan,
                                 Ld_ci_low=np.nanquantile(bl, 0.025), Ld_ci_high=np.nanquantile(bl, 0.975),
                                 boot_undefined_frac=1 - ok.mean()))
                print(f"{metric} {robot} {name}: n={len(ps)} Ld={obs['Ld']:.3f} "
                      f"x_FID={-obs['x_fid']:.2f}s before ref ({obs['status']})", flush=True)
            if metric == "fish_count":
                onsets += [dict(robot=robot, pass_id=p["id"], duration_s=p["duration"],
                                onset_s=onset(p)) for p in passes]

    on = pd.DataFrame(onsets)
    # Post hoc (added after the results were seen): onset as a fraction of
    # pass duration, because turtle passes are 2-5 times longer than AUV passes.
    on["onset_frac_of_duration"] = on["onset_s"] / on["duration_s"]
    tests = []
    t, u = on[on.robot == "turtle"].onset_s, on[on.robot == "auv"].onset_s
    big = 1e6
    for label, x, y in [("primary: no onset ranked last", t.replace(np.inf, big), u.replace(np.inf, big)),
                        ("sensitivity: passes with an onset only", t[np.isfinite(t)], u[np.isfinite(u)]),
                        ("post hoc: onset / pass duration, no onset ranked last",
                         on[on.robot == "turtle"].onset_frac_of_duration.replace(np.inf, big),
                         on[on.robot == "auv"].onset_frac_of_duration.replace(np.inf, big))]:
        r = stats.mannwhitneyu(x, y, alternative="two-sided")
        tests.append(dict(test=label, n_turtle=len(x), n_auv=len(y),
                          median_turtle_s=float(np.median(x)), median_auv_s=float(np.median(y)),
                          U=float(r.statistic), p=float(r.pvalue)))
    summ = on.groupby("robot").agg(n=("onset_s", "size"),
                                   n_no_onset=("onset_s", lambda s: int(np.isinf(s).sum())),
                                   median_onset_s=("onset_s", "median"))
    if not a.onset_only:
        pd.DataFrame(fits).to_csv(OUT / "fits.csv", index=False)
        pd.DataFrame(pres).to_csv(OUT / "pre_entry.csv", index=False)
    on.to_csv(OUT / "onset.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "onset_test.csv", index=False)
    pd.set_option("display.width", 220)
    if fits:
        print(pd.DataFrame(fits).drop(columns=["passes"]).round(3).to_string(index=False))
    print(summ.to_string())
    print(pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
