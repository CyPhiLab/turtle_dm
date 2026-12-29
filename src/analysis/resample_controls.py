"""
Resampling test of each robot against random no-robot clips
(src/analysis/CONTROL_PROTOCOL.md).

Null distribution of the mean over n clips: for each of --partitions seeds,
the no-robot time (before, gap and after periods pooled, or one period with
--period) is cut into clips with the robot length distribution
(period_controls.draw_clips), and --per-partition random subsets of n clips
are drawn without replacement.  The observed mean of the n robot transects is
placed in that distribution:
    p_low  = (1 + #null <= obs) / (R + 1)
    p_high = (1 + #null >= obs) / (R + 1)
    p_two  = min(1, 2 min(p_low, p_high))
Statistics: ratio = sum of delta / sum of baseline (mean of start and end)
over the n clips (primary since the 29 Dec amendment), mean relative delta
(primary before it), mean delta, fraction negative.
The paper's 20 control windows are placed in the null of 20-clip means
(percentile = p_low).

Cameras / responses:
    gp1               fish_count, the paper's computation (period_controls.fast_delta)
    gp4 detections    all_detections (period_controls_gp4, window means)
    gp4 chapters      all_detections, all_fish_like and the functional groups
                      (whole-chapter tracks and labels); BH-FDR across the 8
                      functional groups within each robot and statistic.

    python -m src.analysis.resample_controls --camera gp1
    python -m src.analysis.resample_controls --camera gp4 --source detections
    python -m src.analysis.resample_controls --camera gp4 --source chapters
Writes species_work/period_controls/resample_<camera>[_<source>][_<period>].csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config.transects import TURTLE_TRANSECTS, AUV_TRANSECTS, CONTROL_SEGMENTS
from src.analysis.period_controls import PERIODS, OUT, clip_len, draw_clips, fast_delta

FUNCTIONAL_GROUPS = ["butterfly_angelfish", "mesopredator", "mobile_invertivore",
                     "nocturnal_sheltering", "roving_herbivore", "small_wrasse",
                     "territorial_damselfish", "water_column_planktivore"]
OBSERVED = {"turtle": TURTLE_TRANSECTS, "auv": AUV_TRANSECTS,
            "paper_control": CONTROL_SEGMENTS}


def gp1_table(segs_by_cond: dict) -> pd.DataFrame:
    rows = [dict(id=s["id"], condition=c, metric_name="fish_count", **fast_delta(s))
            for c, segs in segs_by_cond.items() for s in segs]
    d = pd.DataFrame(rows)
    d["base"] = 0.5 * (d["start"] + d["end"])
    return d[["id", "condition", "metric_name", "delta", "rel_delta", "base"]]


def gp4_table_fn(source: str):
    from src.analysis.period_controls_gp4 import Counts, clip_table, lags
    counts, lag = Counts(source), lags()

    def table(segs_by_cond: dict) -> pd.DataFrame:
        d = clip_table(segs_by_cond, counts, lag)
        base = 0.5 * (d["start"] + d["end"])
        d["rel_delta"] = d["delta_middle_vs_ends"] / base.where(base > 0)
        d["base"] = base
        return d.rename(columns={"transect_id": "id", "delta_middle_vs_ends": "delta"})[
            ["id", "condition", "metric_name", "delta", "rel_delta", "base"]]
    return table


STATS = ["ratio", "mean_rel", "mean_delta", "frac_neg"]


def stats_of(d: pd.DataFrame) -> pd.Series:
    b = d["base"].sum()
    return pd.Series({"ratio": d["delta"].sum() / b if b > 0 else np.nan,
                      "mean_rel": d["rel_delta"].mean(), "mean_delta": d["delta"].mean(),
                      "frac_neg": (d["delta"] < 0).mean()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", choices=["gp1", "gp4"], required=True)
    ap.add_argument("--source", choices=["detections", "chapters"], default="detections")
    ap.add_argument("--period", choices=list(PERIODS), default=None,
                    help="use one period only (sensitivity); default pools all three")
    ap.add_argument("--partitions", type=int, default=500)
    ap.add_argument("--per-partition", type=int, default=20)
    a = ap.parse_args(argv)

    table = gp1_table if a.camera == "gp1" else gp4_table_fn(a.source)
    obs = table(OBSERVED)
    metrics = sorted(obs["metric_name"].unique())
    sizes = {c: obs.loc[obs["condition"] == c, "id"].nunique() for c in OBSERVED}
    lengths = [clip_len(s) for s in TURTLE_TRANSECTS + AUV_TRANSECTS]
    periods = [a.period] if a.period else list(PERIODS)

    null = {(m, c): [] for m in metrics for c in OBSERVED}
    pool_sizes = []
    for seed in range(a.partitions):
        rng = np.random.default_rng(seed)
        clips = {per: draw_clips(per, lengths, rng) for per in PERIODS}  # same rng use as period_controls
        pool = table({per: clips[per] for per in periods})
        ids = pool["id"].unique()
        pool_sizes.append(len(ids))
        by_m = {m: g.set_index("id").loc[ids] for m, g in pool.groupby("metric_name")}
        sub_rng = np.random.default_rng(10_000 + seed)
        for _ in range(a.per_partition):
            for c, n in sizes.items():
                if n > len(ids):
                    continue
                pick = sub_rng.choice(ids, size=n, replace=False)
                for m in metrics:
                    null[(m, c)].append(stats_of(by_m[m].loc[pick]).values)
        if seed % 50 == 0:
            print(f"partition {seed}: {len(ids)} clips in pool", flush=True)

    rows = []
    for m in metrics:
        for c in OBSERVED:
            nd = np.array(null[(m, c)])
            if not len(nd):
                continue
            o = stats_of(obs[(obs["metric_name"] == m) & (obs["condition"] == c)])
            for j, stat in enumerate(STATS):
                x = nd[:, j][~np.isnan(nd[:, j])]
                R = len(x)
                p_low = (1 + (x <= o[stat]).sum()) / (R + 1)
                p_high = (1 + (x >= o[stat]).sum()) / (R + 1)
                rows.append(dict(metric_name=m, condition=c, n=sizes[c], statistic=stat,
                                 observed=o[stat], null_median=np.median(x),
                                 null_q025=np.quantile(x, 0.025),
                                 null_q975=np.quantile(x, 0.975), R=R,
                                 p_low=p_low, p_two=min(1.0, 2 * min(p_low, p_high))))
    res = pd.DataFrame(rows)
    fg = res["metric_name"].isin(FUNCTIONAL_GROUPS) & res["condition"].isin(["turtle", "auv"])
    if fg.any():
        from statsmodels.stats.multitest import multipletests
        res["p_two_fdr_groups"] = np.nan
        for _, g in res[fg].groupby(["condition", "statistic"]):
            res.loc[g.index, "p_two_fdr_groups"] = multipletests(g["p_two"], method="fdr_bh")[1]
    name = f"resample_{a.camera}" + (f"_{a.source}" if a.camera == "gp4" else "") + \
        (f"_{a.period}" if a.period else "")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"{name}.csv", index=False)
    print(f"pool size per partition: median {np.median(pool_sizes):.0f} "
          f"(min {min(pool_sizes)}, max {max(pool_sizes)})")
    pd.set_option("display.width", 220)
    print(res.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
