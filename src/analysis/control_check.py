"""
Robot vs no-robot control on GP1 fish_count, with the paper's own code.

The paper's loader (src/utils/trial_loader.py) has no "control" condition,
although config/transects.py defines CONTROL_SEGMENTS (20 x 60 s clips from
the gap between the turtle and AUV sessions). This script adds that entry at
runtime only:

    "control": (CONTROL_SEGMENTS, "GP1", 30 s buffer, default shelter point)

then runs the unchanged preprocessing (preprocess.load_frame_metrics) and
window code (window_summary: medians, start/middle/end on progress) for
fish_count, prints per-condition summaries of delta = middle - (start+end)/2,
and tests each robot against control (Welch t and Mann-Whitney U, two-sided).

Nothing on disk is changed. Usage:
    python -m src.analysis.control_check [--per-clip] [--out CSV]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from config.transects import CONTROL_SEGMENTS
from src.utils import trial_loader
from src.analysis import preprocess
from src.analysis.window_summary import (
    assign_windows, compute_window_summaries, compute_transect_deltas,
)

METRIC = "fish_count"


def register_condition(name: str, segs: list, subdir: str = "GP1",
                       buffer_s: int = 30,
                       shelter_pt=trial_loader._SHELTER_DEFAULT) -> None:
    """Add a condition to the loader config and the preprocess category list
    for this process only."""
    trial_loader._ROBOT_CONFIG[name] = (segs, subdir, buffer_s, shelter_pt)
    if name not in preprocess.CONDITIONS:
        # load_frame_metrics reads the module global when it builds the
        # categorical, so unknown conditions would otherwise become NaN.
        preprocess.CONDITIONS = list(preprocess.CONDITIONS) + [name]


def deltas_for(conditions: list[str], metric: str = METRIC) -> pd.DataFrame:
    df = preprocess.load_frame_metrics(conditions)
    df = df[df["metric_name"] == metric]
    win = compute_window_summaries(assign_windows(df))
    d = compute_transect_deltas(win)
    d["condition"] = d["condition"].astype(str)
    d["metric_name"] = d["metric_name"].astype(str)
    return d


def summary_table(d: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    rows = []
    for c in conditions:
        v = d.loc[d["condition"] == c, "delta_middle_vs_ends"].to_numpy()
        rows.append({
            "condition": c, "n": len(v),
            "mean_delta": v.mean(), "median_delta": np.median(v),
            "negative": f"{(v < 0).sum()}/{len(v)}",
            "sd": v.std(ddof=1),
        })
    return pd.DataFrame(rows)


def robot_vs(d: pd.DataFrame, ref: str, robots=("turtle", "auv")) -> pd.DataFrame:
    ctl = d.loc[d["condition"] == ref, "delta_middle_vs_ends"].to_numpy()
    rows = []
    for r in robots:
        v = d.loc[d["condition"] == r, "delta_middle_vs_ends"].to_numpy()
        rows.append({
            "comparison": f"{r} vs {ref}",
            "mean_diff": v.mean() - ctl.mean(),
            "welch_p": stats.ttest_ind(v, ctl, equal_var=False).pvalue,
            "mannwhitney_p": stats.mannwhitneyu(v, ctl, alternative="two-sided").pvalue,
        })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-clip", action="store_true",
                    help="also print every transect's start/middle/end/delta")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional CSV of per-transect deltas (not in outputs/)")
    args = ap.parse_args(argv)

    register_condition("control", CONTROL_SEGMENTS, "GP1", 30)
    conds = ["turtle", "auv", "control"]
    d = deltas_for(conds)

    pd.set_option("display.width", 160)
    print("\nGP1 fish_count, delta = middle - (start+end)/2 (window medians)")
    print(summary_table(d, conds).to_string(index=False, float_format="%.2f"))
    print()
    print(robot_vs(d, "control").to_string(index=False, float_format="%.3f"))
    if args.per_clip:
        print()
        cols = ["transect_id", "condition", "start", "middle", "end",
                "delta_middle_vs_ends"]
        print(d[cols].to_string(index=False, float_format="%.2f"))
    if args.out:
        if "outputs" in args.out.resolve().parts:
            sys.exit("refusing to write under outputs/")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
