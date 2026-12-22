"""
Does the middle-vs-ends response differ between functional groups?

Applies the paper's GoPro 1 window contrast to GoPro 4 fish counts split by
functional group (labels from merge_labels). Nothing in the GP1 analysis is
changed; its window definitions and tests are imported as they are.

For every transect (all video pieces joined in order, ±buffer included, as in
the GP1 analysis) and every group:
    count per frame  = detections in that frame whose track carries the group
                       (frames with no detection count as 0)
    progress         = position in the buffered clip, 0..1
    window summary   = MEAN count per frame in start / middle / end
                       (the GP1 analysis uses the median; for sparse groups
                       the median is 0 almost everywhere, so the mean is used)
    delta            = middle - (start + end) / 2

Then per group: one-sample tests of delta vs 0 for each condition, and
between-condition tests (AUV vs turtle primary; BH-FDR across groups for that
comparison only, as in the paper).

"all_detections" is every SAM3 detection (labelled or not), the GP4 analogue
of the paper's fish_count. "unlabelled" are detections in tracks too short
(< --min-track-len at crop time) or too small to crop.

Usage:
    python -m src.species.group_response --work species_work/gp4
Writes <work>/analysis/{group_window_means,group_deltas,group_tests}.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from src.analysis.window_summary import assign_windows, compute_transect_deltas
from src.analysis.delta_tests import (
    one_sample_delta_tests, between_condition_tests, apply_fdr, _ci_mean,
)
from src.species.extract_crops import _windows, _map_id, load_offsets

NON_FISH = {"not_fish", "off_target"}


def frame_table(work: Path, conditions, buffer_s, offsets, renames, csv_fps):
    """Per transect: every frame in the buffered clip with its progress."""
    rows = []
    pieces = {}
    for win_id, cond, k, gp1_vid, t0, t1 in _windows(conditions, buffer_s, 0.0, offsets):
        vid = _map_id(gp1_vid, renames)
        f0, f1 = int(t0 * csv_fps), int(t1 * csv_fps)
        pieces.setdefault((win_id, cond), []).append((k, vid, f0, f1))
    for (win_id, cond), ps in pieces.items():
        seq = [(k, vid, f) for k, vid, f0, f1 in sorted(ps) for f in range(f0, f1 + 1)]
        n = len(seq)
        for i, (k, vid, f) in enumerate(seq):
            rows.append((win_id, cond, k, vid, f, i / (n - 1)))
    return pd.DataFrame(rows, columns=["transect_id", "condition", "piece", "video",
                                       "frame", "progress"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--conditions", nargs="+", default=["turtle", "auv", "control", "diver"])
    p.add_argument("--time-offset-file", type=Path, default=Path("config/gp4_clock_lag.csv"))
    p.add_argument("--rename", action="append", default=None)
    p.add_argument("--buffer-s", type=float, default=30.0)
    p.add_argument("--csv-fps", type=float, default=29.97)
    p.add_argument("--min-conf-agreement", type=float, default=0.0,
                   help="Treat tracks whose label vote agreement is below this as unlabelled.")
    a = p.parse_args()
    renames = [tuple(r.split(":", 1)) for r in (a.rename or ["534:407", "533:406"])]
    out = a.work / "analysis"
    out.mkdir(exist_ok=True)

    frames = frame_table(a.work, a.conditions, a.buffer_s,
                         load_offsets(a.time_offset_file), renames, a.csv_fps)

    tl = pd.read_csv(a.work / "labels" / "track_labels.csv")
    tl = tl[tl["group_agreement"] >= a.min_conf_agreement]
    t2g = dict(zip(tl["track"], tl["group"]))

    parts = []
    for f in sorted((a.work / "tracks").glob("*.csv")):
        d = pd.read_csv(f, usecols=["track", "frame", "window"])
        piece = int(f.stem.rsplit("_", 1)[1])
        d["group"] = d["track"].map(t2g).fillna("unlabelled")
        g = d.groupby(["window", "frame", "group"]).size().rename("count").reset_index()
        tot = d.groupby(["window", "frame"]).size().rename("count").reset_index()
        tot["group"] = "all_detections"
        fish = d[~d["group"].isin(NON_FISH)].groupby(["window", "frame"]).size() \
            .rename("count").reset_index()
        fish["group"] = "all_fish_like"
        for x in (g, tot, fish):
            x["piece"] = piece
            parts.append(x)
    counts = pd.concat(parts).rename(columns={"window": "transect_id"})

    groups = sorted(counts["group"].unique())
    wide = counts.pivot_table(index=["transect_id", "piece", "frame"], columns="group",
                              values="count", fill_value=0).reset_index()
    df = frames.merge(wide, on=["transect_id", "piece", "frame"], how="left").fillna(
        {g: 0 for g in groups})
    long = df.melt(id_vars=["transect_id", "condition", "frame", "progress"],
                   value_vars=groups, var_name="metric_name", value_name="value")

    w = assign_windows(long)
    win = (w.groupby(["transect_id", "condition", "metric_name", "window"])["value"]
             .mean().reset_index(name="value_summary"))
    win.to_csv(out / "group_window_means.csv", index=False)
    deltas = compute_transect_deltas(win)
    deltas.to_csv(out / "group_deltas.csv", index=False)

    tests = pd.concat([one_sample_delta_tests(deltas), between_condition_tests(deltas)],
                      ignore_index=True)
    # control: same one-sample test, as a no-disturbance reference
    rows = []
    for m, g in deltas[deltas["condition"] == "control"].groupby("metric_name"):
        v = g["delta_middle_vs_ends"].dropna().to_numpy()
        if len(v) >= 2:
            from scipy import stats
            t, pv = stats.ttest_1samp(v, 0.0)
            lo, hi = _ci_mean(v)
            rows.append(dict(metric_name=m, test_name="control_delta_vs_zero",
                             condition_1="control", n_1=len(v), mean_delta_1=v.mean(),
                             effect_size=v.mean(), ci_lower=lo, ci_upper=hi,
                             t_statistic=t, p_value=pv, primary_or_exploratory="reference"))
    tests = apply_fdr(pd.concat([tests, pd.DataFrame(rows)], ignore_index=True))
    tests.to_csv(out / "group_tests.csv", index=False)
    print(f"wrote {out}/group_window_means.csv, group_deltas.csv, group_tests.csv")


if __name__ == "__main__":
    main()
