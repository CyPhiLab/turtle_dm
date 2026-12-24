"""
No-robot control clips from three periods of recording 0534, compared with
the robot transects on GP1 fish_count.

Periods (GP1 chapter seconds):
    before : GX070534-GX090534 (whole chapters) and GX100534 0-419 s
    gap    : GX140534-GX170534 (whole chapters)
    after  : GX200534 518 s to the end, and GX210534
Control clips are drawn with the same length distribution as the robot
clips (transect duration + 60 s, i.e. 30 s buffers on each side): the 35
robot clip lengths are shuffled and laid end to end, without overlap, from a
random start inside each period, until the period is full.  A clip may span
two chapters (as T3 does), but each buffer stays in one chapter, as the
paper's loader requires.

fish_count delta is computed exactly as in the paper (trial_loader +
preprocess + window_summary: 30-frame centred rolling mean over the
concatenated buffered clip, progress windows, medians, 30 fps frame
convention).  A fast re-implementation is used for the many draws; --check
verifies it against the paper's own code on the turtle, AUV and C1-C20 clips.

Reported per period: absolute delta, relative delta (delta / mean of the
start and end window medians), fraction negative; tests of each robot
against each period: Mann-Whitney U on relative delta, Fisher's exact test on
sign (negative vs not).  Draw 0 is reported in detail; --draws N repeats the
drawing with seeds 0..N-1 and summarises the p-values.

    python -m src.analysis.period_controls --check
    python -m src.analysis.period_controls --draws 200
Writes species_work/period_controls/{clips_draw0.json, gp1_deltas_draw0.csv,
gp1_summary_draw0.csv, gp1_tests_draw0.csv, gp1_tests_draws.csv}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from config.paths import ANNOTATED_VIDEO_DIR, PROJECT_ROOT
from config.transects import TURTLE_TRANSECTS, AUV_TRANSECTS, CONTROL_SEGMENTS

FPS = 30            # the paper's frame convention (trial_loader)
BUFFER_S = 30
OUT = PROJECT_ROOT / "species_work" / "period_controls"

PERIODS = {
    "before": [("GX070534", 0, None), ("GX080534", 0, None), ("GX090534", 0, None),
               ("GX100534", 0, 419)],
    "gap":    [("GX140534", 0, None), ("GX150534", 0, None), ("GX160534", 0, None),
               ("GX170534", 0, None)],
    "after":  [("GX200534", 518, None), ("GX210534", 0, None)],
}

_CACHE: dict[str, np.ndarray] = {}


def counts(video: str) -> np.ndarray:
    """fish_count by frame_num (NaN where the CSV has no row)."""
    if video not in _CACHE:
        df = pd.read_csv(ANNOTATED_VIDEO_DIR / "GP1" / video / "fish_detections.csv",
                         usecols=["frame_ID", "fish_count"])
        f = df["frame_ID"].str.extract(r"(\d+)")[0].astype(int).to_numpy()
        a = np.full(f.max() + 1, np.nan)
        a[f] = df["fish_count"].to_numpy(float)
        _CACHE[video] = a
    return _CACHE[video]


def fast_delta(seg: dict, buffer_s: int = BUFFER_S) -> dict:
    """fish_count windows and delta for one segment, as the paper computes them."""
    bf = buffer_s * FPS
    vals, frames, off = [], [], 0
    vids, starts, ends = seg["videos"], seg["starts"], seg["ends"]
    pv = seg.get("prev_video")
    if pv is not None and starts[0] * FPS < bf:      # as trial_loader
        c = counts(pv)
        pmax = len(c) - 1
        idx = np.arange(max(0, pmax - (bf - int(starts[0] * FPS)) + 1), pmax + 1)
        idx = idx[~np.isnan(c[idx])]
        vals.append(c[idx])
        frames.append(idx - (pmax + 1))
    for i, (v, s, e) in enumerate(zip(vids, starts, ends)):
        c = counts(v)
        fmax = len(c) - 1
        lo = max(0, int(s * FPS) - bf) if i == 0 else 0
        hi = int(e * FPS) + bf if i == len(vids) - 1 else fmax
        idx = np.arange(lo, min(hi, fmax) + 1)
        idx = idx[~np.isnan(c[idx])]
        vals.append(c[idx])
        frames.append(idx + off)
        off += fmax + 1
    y = np.concatenate(vals)
    fr = np.concatenate(frames)
    y = pd.Series(y).rolling(FPS, center=True, min_periods=1).mean().to_numpy()
    prog = (fr - fr.min()) / (fr.max() - fr.min())
    w = {"start": np.median(y[(prog >= 0) & (prog <= 0.25)]),
         "middle": np.median(y[(prog >= 0.375) & (prog <= 0.625)]),
         "end": np.median(y[(prog >= 0.75) & (prog <= 1.0)])}
    d = w["middle"] - 0.5 * (w["start"] + w["end"])
    return dict(**w, delta=d, rel_delta=d / (0.5 * (w["start"] + w["end"])))


def clip_len(seg: dict) -> float:
    """Transect duration + 2 buffers, on the paper's chapter-end convention."""
    core = sum(e - s for s, e in zip(seg["starts"], seg["ends"]))
    return core + 2 * BUFFER_S


def chapter_len(v: str) -> float:
    return (len(counts(v))) / FPS   # what the loader can actually read


def draw_clips(period: str, lengths: list[float], rng: np.random.Generator) -> list[dict]:
    """Lay shuffled clip lengths end to end inside the period."""
    parts = [(v, a, chapter_len(v) if b is None else b) for v, a, b in PERIODS[period]]
    # continuous period timeline: list of (video, chapter_t0, chapter_t1, tl0)
    tl, t = [], 0.0
    for v, a, b in parts:
        tl.append((v, a, b, t))
        t += b - a
    total = t

    def locate(x):
        for v, a, b, t0 in tl:
            if t0 <= x < t0 + (b - a) or (x == total and t0 + (b - a) == total):
                return v, a + (x - t0)
        raise ValueError(x)

    order = list(rng.permutation(lengths))
    pos = rng.uniform(0, min(order[0], 60.0))   # random start
    clips, i, k = [], 0, 1
    while True:
        L = order[i % len(order)]
        if pos + L > total:
            break
        a, b = pos, pos + L
        va, ta = locate(a)
        vs, ts = locate(a + BUFFER_S)
        ve, te = locate(b - BUFFER_S)
        vb, tb = locate(min(b, total - 1e-6))
        if va != vs:        # start buffer crosses a chapter: move to that chapter
            pos = next(t0 for v, a_, b_, t0 in tl if v == vs)
            continue
        if ve != vb:        # end buffer crosses a chapter: skip ahead
            pos = next(t0 for v, a_, b_, t0 in tl if v == vb)
            continue
        vids = [v for v, *_ in tl]
        span = vids[vids.index(vs):vids.index(ve) + 1]
        starts = [round(ts, 3)] + [0] * (len(span) - 1)
        ends = [round(chapter_len(v), 3) for v in span[:-1]] + [round(te, 3)]
        clips.append({"id": f"{period}_{k}", "videos": span,
                      "starts": [float(x) for x in starts], "ends": [float(x) for x in ends], "len_s": round(float(L), 1)})
        k += 1
        i += 1
        pos = b
    return clips


def robot_table() -> pd.DataFrame:
    rows = []
    for cond, segs in (("turtle", TURTLE_TRANSECTS), ("auv", AUV_TRANSECTS),
                       ("paper_control", CONTROL_SEGMENTS)):
        for s in segs:
            rows.append(dict(id=s["id"], period=cond, **fast_delta(s)))
    return pd.DataFrame(rows)


def check() -> None:
    """Compare fast_delta with the paper's loader + window code."""
    from src.analysis.control_check import register_condition, deltas_for
    register_condition("control", CONTROL_SEGMENTS, "GP1", 30)
    ref = deltas_for(["turtle", "auv", "control"]).set_index("transect_id")
    fast = robot_table().set_index("id")
    j = fast.join(ref[["start", "middle", "end", "delta_middle_vs_ends"]], rsuffix="_paper")
    diff = (j["delta"] - j["delta_middle_vs_ends"]).abs()
    print(j[["delta", "delta_middle_vs_ends"]].round(3).to_string())
    print(f"max |fast - paper| = {diff.max():.2e} over {diff.notna().sum()} clips")


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    return (d.groupby("period")
             .agg(n=("delta", "size"), mean_delta=("delta", "mean"),
                  median_delta=("delta", "median"), sd_delta=("delta", "std"),
                  mean_rel=("rel_delta", "mean"), median_rel=("rel_delta", "median"),
                  frac_negative=("delta", lambda x: (x < 0).mean()))
             .reset_index())


def tests(d: pd.DataFrame, refs=("before", "gap", "after", "paper_control")) -> pd.DataFrame:
    rows = []
    for r in ("turtle", "auv"):
        x = d[d["period"] == r]
        for p in refs:
            y = d[d["period"] == p]
            if len(y) < 2:
                continue
            _, p_mw = stats.mannwhitneyu(x["rel_delta"], y["rel_delta"],
                                         alternative="two-sided")
            tab = [[(x["delta"] < 0).sum(), (x["delta"] >= 0).sum()],
                   [(y["delta"] < 0).sum(), (y["delta"] >= 0).sum()]]
            orr, p_f = stats.fisher_exact(tab)
            rows.append(dict(robot=r, period=p, n_robot=len(x), n_period=len(y),
                             median_rel_robot=x["rel_delta"].median(),
                             median_rel_period=y["rel_delta"].median(),
                             neg_robot=f"{tab[0][0]}/{len(x)}",
                             neg_period=f"{tab[1][0]}/{len(y)}",
                             p_mannwhitney_rel=p_mw, odds_ratio_neg=orr,
                             p_fisher_sign=p_f))
    return pd.DataFrame(rows)


def run_draw(seed: int, robots: pd.DataFrame, lengths) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    rows, clips = [], {}
    for per in PERIODS:
        cl = draw_clips(per, lengths, rng)
        clips[per] = cl
        for c in cl:
            rows.append(dict(id=c["id"], period=per, **fast_delta(c)))
    return pd.concat([robots, pd.DataFrame(rows)], ignore_index=True), clips


def gp4_group_tests(deltas_csv: Path) -> pd.DataFrame:
    """Robot vs period tests per GP4 group from group_response's deltas file.

    Relative delta = delta / mean(start, end); clips whose start and end
    means are both 0 for a group have no relative delta and are left out of
    the Mann-Whitney test (but kept in the sign test, where delta = 0 counts
    as not negative).
    """
    d = deltas_csv.copy() if isinstance(deltas_csv, pd.DataFrame) else pd.read_csv(deltas_csv)
    base = 0.5 * (d["start"] + d["end"])
    d["rel_delta"] = np.where(base > 0, d["delta_middle_vs_ends"] / base.where(base > 0), np.nan)
    d = d.rename(columns={"delta_middle_vs_ends": "delta", "condition": "period"})
    rows = []
    for g, dg in d.groupby("metric_name"):
        summ = summarise(dg.dropna(subset=["delta"]))
        for r in ("turtle", "auv"):
            x = dg[dg["period"] == r]
            for per in ("before", "gap", "after", "control"):
                y = dg[dg["period"] == per]
                if len(y) < 2 or len(x) < 2:
                    continue
                xr, yr = x["rel_delta"].dropna(), y["rel_delta"].dropna()
                p_mw = (stats.mannwhitneyu(xr, yr, alternative="two-sided")[1]
                        if len(xr) >= 2 and len(yr) >= 2 else np.nan)
                tab = [[(x["delta"] < 0).sum(), (x["delta"] >= 0).sum()],
                       [(y["delta"] < 0).sum(), (y["delta"] >= 0).sum()]]
                rows.append(dict(group=g, robot=r, period=per, n_robot=len(x), n_period=len(y),
                                 mean_delta_robot=x["delta"].mean(),
                                 mean_delta_period=y["delta"].mean(),
                                 median_rel_robot=xr.median(), median_rel_period=yr.median(),
                                 n_rel_robot=len(xr), n_rel_period=len(yr),
                                 neg_robot=f"{tab[0][0]}/{len(x)}",
                                 neg_period=f"{tab[1][0]}/{len(y)}",
                                 p_mannwhitney_rel=p_mw,
                                 p_fisher_sign=stats.fisher_exact(tab)[1]))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--gp4-deltas", type=Path, default=None,
                    help="group_deltas CSV from group_response run on the draw-0 clips; "
                         "writes gp4_group_tests_draw0.csv")
    a = ap.parse_args(argv)
    if a.gp4_deltas:
        t = gp4_group_tests(a.gp4_deltas)
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / "gp4_group_tests_draw0.csv", index=False)
        pd.set_option("display.width", 250)
        print(t.to_string(index=False, float_format="%.3f"))
        return
    if a.check:
        check()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lengths = [clip_len(s) for s in TURTLE_TRANSECTS + AUV_TRANSECTS]
    robots = robot_table()
    d0, clips0 = run_draw(0, robots, lengths)
    (OUT / "clips_draw0.json").write_text(json.dumps(clips0, indent=1))
    d0.to_csv(OUT / "gp1_deltas_draw0.csv", index=False)
    s0, t0 = summarise(d0), tests(d0)
    s0.to_csv(OUT / "gp1_summary_draw0.csv", index=False)
    t0.to_csv(OUT / "gp1_tests_draw0.csv", index=False)
    pd.set_option("display.width", 200)
    print("robot clip lengths (s): min %.0f median %.0f max %.0f" %
          (min(lengths), np.median(lengths), max(lengths)))
    print("\nDraw 0 (seed 0)\n" + s0.to_string(index=False, float_format="%.3f"))
    print("\n" + t0.to_string(index=False, float_format="%.3f"))
    if a.draws > 1:
        allt = []
        for seed in range(a.draws):
            d, _ = run_draw(seed, robots, lengths)
            t = tests(d, refs=("before", "gap", "after"))
            t["seed"] = seed
            s = summarise(d)
            t = t.merge(s[["period", "mean_rel", "frac_negative"]], on="period")
            allt.append(t)
        allt = pd.concat(allt)
        allt.to_csv(OUT / "gp1_tests_draws.csv", index=False)
        g = allt.groupby(["robot", "period"]).agg(
            n_period_median=("n_period", "median"),
            p_mw_median=("p_mannwhitney_rel", "median"),
            frac_p_mw_lt05=("p_mannwhitney_rel", lambda x: (x < 0.05).mean()),
            p_fisher_median=("p_fisher_sign", "median"),
            frac_p_fisher_lt05=("p_fisher_sign", lambda x: (x < 0.05).mean()),
            period_frac_neg_median=("frac_negative", "median"),
            period_mean_rel_median=("mean_rel", "median")).reset_index()
        print(f"\nAcross {a.draws} draws\n" + g.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
