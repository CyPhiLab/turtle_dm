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

Buffers are per condition, as in the paper's loader (_ROBOT_CONFIG in
src/utils/trial_loader.py): 30 s for turtle, AUV and control, 40 s for diver.
Override with --buffer COND=SECONDS.  The track files in <work>/tracks must
cover the buffered clip; the script stops if a clip runs more than 1 s past
the tracked frames while SAM3 found fish there (e.g. diver at 40 s with tracks
cut at 30 s).  Frames past the end of a video's detection file are dropped.

Tests per group (columns test_name / comparison in group_tests.csv):
  * vs zero      one-sample t (+ Wilcoxon) of each condition's delta against 0.
                 These do NOT test for a robot effect: the no-robot control
                 is also negative.
  * vs control   turtle vs control and AUV vs control: Welch t, Mann-Whitney U
                 and a permutation test on the deltas.
  * between      AUV vs turtle (the paper's primary), diver vs turtle, diver vs AUV.
FDR: p_value_fdr is the paper's apply_fdr (AUV vs turtle, BH over every metric
row).  p_welch_fdr_groups and p_mw_fdr_groups apply BH separately within each
two-sample comparison, across the eight functional groups only.

"all_detections" is every SAM3 detection (labelled or not), the GP4 analogue
of the paper's fish_count. "unlabelled" are detections in tracks too short
(< --min-track-len at crop time) or too small to crop, and with
--min-confidence also tracks whose label confidence is below the cutoff.
--codes-of GROUP adds one metric per species code in that group
("code:<code>"), outside the FDR families.

Usage:
    python -m src.species.group_response --work species_work/gp4
    python -m src.species.group_response --work species_work/gp4 \\
        --min-confidence medium --tag _conf_medium
Writes <work>/analysis/{group_window_means,group_deltas,group_tests}<tag>.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.window_summary import assign_windows, compute_transect_deltas
from src.analysis.delta_tests import (
    one_sample_delta_tests, between_condition_tests, apply_fdr, _ci_mean,
    _ci_difference, _permutation_test,
)
from src.species.extract_crops import _windows, _map_id, load_offsets, register_segments

NON_FISH = {"not_fish", "off_target"}
FUNCTIONAL_GROUPS = ["butterfly_angelfish", "mesopredator", "mobile_invertivore",
                     "nocturnal_sheltering", "roving_herbivore", "small_wrasse",
                     "territorial_damselfish", "water_column_planktivore"]
DEFAULT_BUFFER = {"turtle": 30.0, "auv": 30.0, "control": 30.0, "diver": 40.0,
                  "shark": 40.0}
CONF_RANK = {"low": 0, "medium": 1, "high": 2}
COMPARISON = {
    "turtle_delta_vs_zero": "turtle vs zero",
    "auv_delta_vs_zero": "auv vs zero",
    "diver_delta_vs_zero": "diver vs zero",
    "control_delta_vs_zero": "control vs zero",
    "turtle_minus_control_delta": "turtle vs control",
    "auv_minus_control_delta": "auv vs control",
    "auv_minus_turtle_delta": "auv vs turtle",
    "diver_minus_turtle_delta": "diver vs turtle",
    "diver_minus_auv_delta": "diver vs auv",
}


def frame_table(conditions, buffers, offsets, renames, csv_fps):
    """Per transect: every frame in the buffered clip with its progress."""
    rows = []
    pieces = {}
    for cond in conditions:
        for win_id, c, k, gp1_vid, t0, t1 in _windows([cond], buffers[cond], 0.0, offsets):
            vid = _map_id(gp1_vid, renames)
            f0, f1 = int(t0 * csv_fps), int(t1 * csv_fps)
            pieces.setdefault((win_id, c), []).append((k, vid, f0, f1))
    for (win_id, cond), ps in pieces.items():
        seq = [(k, vid, f) for k, vid, f0, f1 in sorted(ps) for f in range(f0, f1 + 1)]
        n = len(seq)
        for i, (k, vid, f) in enumerate(seq):
            rows.append((win_id, cond, k, vid, f, i / (n - 1)))
    return pd.DataFrame(rows, columns=["transect_id", "condition", "piece", "video",
                                       "frame", "progress"])


DET_DIR = Path("data/GP4")


def detection_counts(videos) -> dict[str, pd.Series]:
    """SAM3 fish_count per frame for each GP4 video (index = frame number)."""
    out = {}
    for v in videos:
        d = pd.read_csv(DET_DIR / v / "fish_detections.csv", usecols=["frame_ID", "fish_count"])
        out[v] = d.set_index(d["frame_ID"].str[6:].astype(int))["fish_count"].sort_index()
    return out


def clip_to_detections(frames: pd.DataFrame, det: dict[str, pd.Series]) -> pd.DataFrame:
    """Drop frames past the end of a video's detection file (a clip that ends at
    the end of a chapter can ask for a frame or two beyond the last one, because
    chapter lengths are converted from seconds), and recompute progress."""
    last = frames["video"].map({v: s.index.max() for v, s in det.items()})
    keep = frames[frames["frame"] <= last].copy()
    dropped = len(frames) - len(keep)
    if dropped:
        print(f"{dropped} requested frames past the end of a detection file dropped")
        keep["progress"] = keep.groupby("transect_id").cumcount() / \
            (keep.groupby("transect_id")["frame"].transform("size") - 1)
    return keep


def check_coverage(frames: pd.DataFrame, tracks: pd.DataFrame, csv_fps: float,
                   det: dict[str, pd.Series]) -> None:
    """Stop if a buffered clip extends past the tracked frames while SAM3 found
    fish there (frames with no detection have no tracks and correctly count 0)."""
    tol = csv_fps  # 1 s
    need = frames.groupby(["transect_id", "piece"]).agg(
        min=("frame", "min"), max=("frame", "max"), video=("video", "first"))
    have = tracks.groupby(["window", "piece"])["frame"].agg(["min", "max"])
    have.index.names = ["transect_id", "piece"]
    j = need.join(have, rsuffix="_tracked", how="left")
    # a piece with no tracks at all: every frame of it must be fish-free
    j["min_tracked"] = j["min_tracked"].fillna(np.inf)
    j["max_tracked"] = j["max_tracked"].fillna(-np.inf)

    def fish_in(r, lo, hi):
        s = det[r["video"]]
        return int(s[(s.index >= lo) & (s.index <= hi)].sum())
    j["fish_before"] = [fish_in(r, r["min"], r["min_tracked"] - tol - 1) for _, r in j.iterrows()]
    j["fish_after"] = [fish_in(r, r["max_tracked"] + tol + 1, r["max"]) for _, r in j.iterrows()]
    bad = j[((j["min"] < j["min_tracked"] - tol) & (j["fish_before"] > 0)) |
            ((j["max"] > j["max_tracked"] + tol) & (j["fish_after"] > 0))]
    if len(bad):
        sys.exit("Tracks do not cover the buffered clip (use a work dir whose tracks "
                 "were cut with this buffer):\n" + bad.to_string())


def track_labels(work: Path, min_conf: str | None) -> pd.DataFrame:
    tl = pd.read_csv(work / "labels" / "track_labels.csv")
    if min_conf:
        cl = pd.read_csv(work / "labels" / "crop_labels.csv", usecols=["track", "confidence"])
        cl["rank"] = cl["confidence"].map(CONF_RANK)
        # one crop per track; if a track ever has several, keep the lowest
        conf = cl.groupby("track")["rank"].min()
        tl["conf_rank"] = tl["track"].map(conf)
        tl = tl[tl["conf_rank"] >= CONF_RANK[min_conf]]
    return tl


def vs_control_tests(deltas: pd.DataFrame, ref: str = "control") -> pd.DataFrame:
    rows = []
    for metric, mdf in deltas.groupby("metric_name"):
        y = mdf.loc[mdf["condition"] == ref, "delta_middle_vs_ends"].dropna().values
        for cond in ("turtle", "auv"):
            x = mdf.loc[mdf["condition"] == cond, "delta_middle_vs_ends"].dropna().values
            if len(x) < 2 or len(y) < 2:
                continue
            t, p_t = stats.ttest_ind(x, y, equal_var=False)
            _, p_mw = stats.mannwhitneyu(x, y, alternative="two-sided")
            _, p_perm = _permutation_test(x, y)
            lo, hi = _ci_difference(x, y)
            rows.append(dict(
                metric_name=metric, test_name=f"{cond}_minus_{ref}_delta",
                condition_1=cond, condition_2=ref, n_1=len(x), n_2=len(y),
                mean_delta_1=x.mean(), mean_delta_2=y.mean(),
                median_delta_1=np.median(x), median_delta_2=np.median(y),
                effect_size=x.mean() - y.mean(), ci_lower=lo, ci_upper=hi,
                t_statistic=t, p_value=p_t, p_value_fdr=np.nan,
                p_mann_whitney=p_mw, p_permutation=p_perm,
                test_type="welch_t + mann_whitney + permutation",
                primary_or_exploratory="reference_control"))
    return pd.DataFrame(rows)


def control_vs_zero(deltas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in deltas[deltas["condition"] == "control"].groupby("metric_name"):
        v = g["delta_middle_vs_ends"].dropna().to_numpy()
        if len(v) >= 2:
            t, pv = stats.ttest_1samp(v, 0.0)
            lo, hi = _ci_mean(v)
            rows.append(dict(metric_name=m, test_name="control_delta_vs_zero",
                             condition_1="control", n_1=len(v), mean_delta_1=v.mean(),
                             median_delta_1=np.median(v),
                             effect_size=v.mean(), ci_lower=lo, ci_upper=hi,
                             t_statistic=t, p_value=pv, primary_or_exploratory="reference"))
    return pd.DataFrame(rows)


def group_fdr(tests: pd.DataFrame) -> pd.DataFrame:
    """BH within each two-sample comparison, across the functional groups."""
    from statsmodels.stats.multitest import multipletests
    tests["p_welch_fdr_groups"] = np.nan
    tests["p_mw_fdr_groups"] = np.nan
    two = tests["condition_2"].notna()
    for name in tests.loc[two, "test_name"].unique():
        m = (tests["test_name"] == name) & tests["metric_name"].isin(FUNCTIONAL_GROUPS)
        if m.sum() == 0:
            continue
        tests.loc[m, "p_welch_fdr_groups"] = multipletests(
            tests.loc[m, "p_value"], method="fdr_bh")[1]
        tests.loc[m, "p_mw_fdr_groups"] = multipletests(
            tests.loc[m, "p_mann_whitney"], method="fdr_bh")[1]
    return tests


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--conditions", nargs="+", default=["turtle", "auv", "control", "diver"])
    p.add_argument("--time-offset-file", type=Path, default=Path("config/gp4_clock_lag.csv"))
    p.add_argument("--rename", action="append", default=None)
    p.add_argument("--buffer", action="append", default=[], metavar="COND=SECONDS",
                   help="Per-condition buffer; defaults "
                        + ", ".join(f"{k}={v:g}" for k, v in DEFAULT_BUFFER.items()))
    p.add_argument("--csv-fps", type=float, default=29.97)
    p.add_argument("--min-confidence", choices=["low", "medium", "high"], default=None,
                   help="Count tracks whose label confidence is below this as unlabelled.")
    p.add_argument("--codes-of", action="append", default=[], metavar="GROUP",
                   help="Also report one metric per species code in GROUP.")
    p.add_argument("--segments-json", type=Path, default=None,
                   help="Extra conditions as in extract_crops (buffer 30 s unless --buffer).")
    p.add_argument("--controls", nargs="+", default=["control"],
                   help="Reference conditions for the robot-vs-control tests.")
    p.add_argument("--tag", default="", help="Suffix for the output file names.")
    a = p.parse_args()
    renames = [tuple(r.split(":", 1)) for r in (a.rename or ["534:407", "533:406"])]
    register_segments(a.segments_json)
    buffers = {c: 30.0 for c in a.conditions}
    buffers.update(DEFAULT_BUFFER)
    for b in a.buffer:
        k, v = b.split("=")
        buffers[k] = float(v)
    out = a.work / "analysis"
    out.mkdir(exist_ok=True)

    frames = frame_table(a.conditions, buffers, load_offsets(a.time_offset_file),
                         renames, a.csv_fps)
    det = detection_counts(frames["video"].unique())
    frames = clip_to_detections(frames, det)

    tl = track_labels(a.work, a.min_confidence)
    t2g = dict(zip(tl["track"], tl["group"]))
    t2c = dict(zip(tl["track"], tl["code"]))
    kept = tl.groupby("group").size()

    wanted_windows = set(frames["transect_id"])
    parts, raw = [], []
    for f in sorted((a.work / "tracks").glob("*.csv")):
        d = pd.read_csv(f, usecols=["track", "frame", "window"])
        if d.empty or d["window"].iloc[0] not in wanted_windows:
            continue
        piece = int(f.stem.rsplit("_", 1)[1])
        d["piece"] = piece
        raw.append(d[["window", "piece", "frame"]])
        d["group"] = d["track"].map(t2g).fillna("unlabelled")
        g = d.groupby(["window", "frame", "group"]).size().rename("count").reset_index()
        tot = d.groupby(["window", "frame"]).size().rename("count").reset_index()
        tot["group"] = "all_detections"
        fish = d[~d["group"].isin(NON_FISH)].groupby(["window", "frame"]).size() \
            .rename("count").reset_index()
        fish["group"] = "all_fish_like"
        xs = [g, tot, fish]
        for grp in a.codes_of:
            dc = d[d["group"] == grp].assign(group=lambda x: "code:" + x["track"].map(t2c))
            xs.append(dc.groupby(["window", "frame", "group"]).size()
                      .rename("count").reset_index())
        for x in xs:
            x["piece"] = piece
            parts.append(x)
    check_coverage(frames, pd.concat(raw), a.csv_fps, det)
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
    win.to_csv(out / f"group_window_means{a.tag}.csv", index=False)
    deltas = compute_transect_deltas(win)
    deltas.to_csv(out / f"group_deltas{a.tag}.csv", index=False)

    tests = pd.concat([one_sample_delta_tests(deltas), control_vs_zero(deltas),
                       *[vs_control_tests(deltas, r) for r in a.controls],
                       between_condition_tests(deltas)],
                      ignore_index=True)
    tests = group_fdr(apply_fdr(tests))
    tests.insert(1, "comparison", tests["test_name"].map(COMPARISON).fillna(
        tests["condition_1"] + " vs " + tests["condition_2"].fillna("zero")))
    tests["buffer_s"] = tests["condition_1"].map(buffers).astype(str) + \
        np.where(tests["condition_2"].notna(),
                 "/" + tests["condition_2"].map(buffers).astype(str), "")
    tests["min_confidence"] = a.min_confidence or "none"
    tests.to_csv(out / f"group_tests{a.tag}.csv", index=False)
    kept.rename("tracks_kept").to_csv(out / f"group_tracks_kept{a.tag}.csv")
    print("buffers:", {c: buffers[c] for c in a.conditions},
          "min_confidence:", a.min_confidence)
    print(f"wrote {out}/group_*{a.tag}.csv")


if __name__ == "__main__":
    main()
