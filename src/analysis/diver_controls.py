"""
Same-day controls for the four diver passes (14 Nov, GP1 recording 0533).

Plan: src/analysis/SESSION_FID_PLAN.md, section 4.  The resampling test is
the one in resample_controls.py: the diver mean (n = 4) is placed among means
of 4 random no-diver clips with the diver clip lengths (transect + 40 s
buffer on each side), drawn end to end from a random start in the no-diver
time, 500 partitions x 20 subsets.  Statistics: ratio (sum delta / sum
baseline; primary) and mean relative delta.

No-diver time on 14 Nov (GP1 seconds): GX010533 400-555 s (after the camera
was placed; before diver_1 - 40 s) and GX020533 290 s to the end (after
diver_4 + 40 s).  The span between is left out because divers are in the
water between passes.

Responses:
    gp1          fish_count, the paper's computation (period_controls.fast_delta,
                 checked equal to the paper's loader for the four diver passes)
    gp4          all_detections on GoPro 4 (needs SAM3 on every frame of
                 GX010406 / GX020406; --camera gp4 stops if it is missing)
Secondary null (--null nov15): the same diver clip lengths drawn from the
15 Nov no-robot time (before, gap and after pooled).  Another day; labelled
as such.

    python -m src.analysis.diver_controls --camera gp1 [--null same_day|nov15]
    python -m src.analysis.diver_controls --camera gp4 --null nov15
Writes species_work/period_controls/resample_diver_<camera>_<null>.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config.paths import ANNOTATED_VIDEO_DIR
from config.transects import DIVER_TRANSECTS
from src.analysis import period_controls as pc
from src.analysis.resample_controls import STATS, stats_of

BUFFER_S = 40.0
CSV_FPS = 29.97
SAME_DAY = {"diver_day": [("GX010533", 400, 555), ("GX020533", 290, None)]}
NOV15 = {"pooled": [p for per in pc.PERIODS.values() for p in per]}


def load_gp1_diver_day() -> None:
    """Put the diver-day GP1 counts into period_controls' cache (data/diver)."""
    for v in ("GX010533", "GX020533"):
        df = pd.read_csv(ANNOTATED_VIDEO_DIR / "diver" / v / "fish_detections.csv",
                         usecols=["frame_ID", "fish_count"])
        f = df["frame_ID"].str.extract(r"(\d+)")[0].astype(int).to_numpy()
        a = np.full(f.max() + 1, np.nan)
        a[f] = df["fish_count"].to_numpy(float)
        pc._CACHE[v] = a


def chapter_len(v: str) -> float:
    return len(pc.counts(v)) / pc.FPS


def clip_len(seg: dict) -> float:
    return sum(e - s for s, e in zip(seg["starts"], seg["ends"])) + 2 * BUFFER_S


def draw(periods: dict, lengths: list[float], rng) -> list[dict]:
    """period_controls.draw_clips with a 40 s buffer and any period list."""
    clips, k = [], 1
    order = list(rng.permutation(lengths))
    i = 0
    for name, parts in periods.items():
        parts = [(v, a, chapter_len(v) if b is None else b) for v, a, b in parts]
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

        pos = rng.uniform(0, min(order[0], 60.0))
        while True:
            L = order[i % len(order)]
            if pos + L > total:
                break
            a, b = pos, pos + L
            va, _ = locate(a)
            vs, ts = locate(a + BUFFER_S)
            ve, te = locate(b - BUFFER_S)
            vb, _ = locate(min(b, total - 1e-6))
            if va != vs:
                pos = next(t0 for v, *_r, t0 in tl if v == vs)
                continue
            if ve != vb:
                pos = next(t0 for v, *_r, t0 in tl if v == vb)
                continue
            vids = [v for v, *_ in tl]
            span = vids[vids.index(vs):vids.index(ve) + 1]
            # a clip may not join pieces that are not contiguous in time
            if len(span) > 1 and any(tl[vids.index(v)][1] != 0 for v in span[1:]):
                pos = next(t0 for v, *_r, t0 in tl if v == ve)
                continue
            starts = [ts] + [0.0] * (len(span) - 1)
            ends = [chapter_len(v) for v in span[:-1]] + [te]
            clips.append({"id": f"{name}_{k}", "videos": span, "starts": starts, "ends": ends})
            k += 1
            i += 1
            pos = b
    return clips


def gp1_table(segs: list[dict], cond: str) -> pd.DataFrame:
    rows = []
    for s in segs:
        r = pc.fast_delta(s, int(BUFFER_S))
        rows.append(dict(id=s["id"], condition=cond, metric_name="fish_count", delta=r["delta"],
                         rel_delta=r["rel_delta"], base=0.5 * (r["start"] + r["end"])))
    return pd.DataFrame(rows)


def gp4_table_fn():
    from src.analysis.period_controls_gp4 import Counts, lags, WINDOWS
    counts, lag = Counts("detections"), lags()

    def table(segs: list[dict], cond: str) -> pd.DataFrame:
        rows = []
        for s in segs:
            parts, n = [], len(s["videos"])
            for k, (v, a, b) in enumerate(zip(s["videos"], s["starts"], s["ends"])):
                t0 = max(0.0, a + lag[v] - (BUFFER_S if k == 0 else 0.0))
                t1 = b + lag[v] + (BUFFER_S if k == n - 1 else 0.0)
                c = counts[v.replace("534", "407").replace("533", "406")]
                f = np.arange(int(t0 * CSV_FPS), min(int(t1 * CSV_FPS), c.index.max()) + 1)
                missing = np.setdiff1d(f, c.index)
                if len(missing):
                    sys.exit(f"{s['id']}: {len(missing)} GP4 frames without SAM3 detections "
                             f"in {v}; run SAM3 on every frame of the diver-day chapters first")
                parts.append(c.loc[f, "all_detections"])
            y = pd.concat(parts, ignore_index=True).to_numpy(float)
            prog = np.arange(len(y)) / (len(y) - 1)
            w = {nm: y[(prog >= lo) & (prog <= hi)].mean() for nm, (lo, hi) in WINDOWS.items()}
            base = 0.5 * (w["start"] + w["end"])
            d = w["middle"] - base
            rows.append(dict(id=s["id"], condition=cond, metric_name="all_detections", delta=d,
                             rel_delta=d / base if base > 0 else np.nan, base=base))
        return pd.DataFrame(rows)
    return table


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", choices=["gp1", "gp4"], required=True)
    ap.add_argument("--null", choices=["same_day", "nov15"], default="same_day")
    ap.add_argument("--partitions", type=int, default=500)
    ap.add_argument("--per-partition", type=int, default=20)
    a = ap.parse_args(argv)

    if a.camera == "gp1":
        load_gp1_diver_day()
        table = gp1_table
    else:
        table = gp4_table_fn()
        if a.null == "same_day":
            load_gp1_diver_day()      # chapter lengths for drawing come from GP1
    periods = SAME_DAY if a.null == "same_day" else NOV15
    lengths = [clip_len(s) for s in DIVER_TRANSECTS]
    obs = table(DIVER_TRANSECTS, "diver")
    o = stats_of(obs)
    n = len(obs)

    null, pool_sizes = [], []
    for seed in range(a.partitions):
        rng = np.random.default_rng(seed)
        clips = draw(periods, lengths, rng)
        pool = table(clips, "control").set_index("id")
        pool_sizes.append(len(pool))
        sub = np.random.default_rng(10_000 + seed)
        for _ in range(a.per_partition):
            if len(pool) < n:
                continue
            null.append(stats_of(pool.loc[sub.choice(pool.index, n, replace=False)]).values)
    nd = np.array(null)
    rows = []
    for j, stat in enumerate(STATS):
        x = nd[:, j][~np.isnan(nd[:, j])] if len(nd) else np.array([])
        R = len(x)
        p_low = (1 + (x <= o[stat]).sum()) / (R + 1)
        p_high = (1 + (x >= o[stat]).sum()) / (R + 1)
        rows.append(dict(metric_name=obs["metric_name"].iloc[0], condition="diver", n=n,
                         null=a.null, statistic=stat, observed=o[stat],
                         null_median=np.median(x) if R else np.nan,
                         null_q025=np.quantile(x, 0.025) if R else np.nan,
                         null_q975=np.quantile(x, 0.975) if R else np.nan,
                         null_min=x.min() if R else np.nan, R=R,
                         clips_per_partition_median=float(np.median(pool_sizes)),
                         clips_per_partition_min=int(min(pool_sizes)),
                         p_low=p_low, p_two=min(1.0, 2 * min(p_low, p_high))))
    res = pd.DataFrame(rows)
    out = pc.OUT / f"resample_diver_{a.camera}_{a.null}.csv"
    res.to_csv(out, index=False)
    obs.to_csv(pc.OUT / f"diver_deltas_{a.camera}.csv", index=False)
    pd.set_option("display.width", 220)
    print(obs.round(3).to_string(index=False))
    print(res.round(4).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
