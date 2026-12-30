"""
GP4 versions of reviewer checks 1 (pass order) and 2 (duration).

Plan: src/analysis/SESSION_FID_PLAN.md, section 5 (sensitivity check).  The
check functions are imported unchanged from reviewer_checks.py; only the
input differs: per-pass delta, start and end from GP4 whole-chapter counts
(window means, as in group_response), for all_detections and each functional
group whose mean start-window level is at least 0.05 in both robots.
BH-FDR is applied across the functional groups, separately for each robot
and test; all_detections is reported outside the family.

    python -m src.analysis.reviewer_checks_gp4
Writes results/reviewer_checks_gp4/{1_pass_order,2_duration,groups_used}.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from config.paths import PROJECT_ROOT
from src.analysis.reviewer_checks import check_pass_order, check_duration

SRC = PROJECT_ROOT / "species_work" / "period_controls" / "gp4_chapters_deltas_draw0.csv"
OUT = PROJECT_ROOT / "results" / "reviewer_checks_gp4"
GROUPS = ["butterfly_angelfish", "mesopredator", "mobile_invertivore", "nocturnal_sheltering",
          "roving_herbivore", "small_wrasse", "territorial_damselfish", "water_column_planktivore"]
SPARSE = 0.05


def bh(df: pd.DataFrame, pcol: str, by: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    fam = df[df["metric"].isin(GROUPS)]
    for _, g in fam.groupby(by):
        ok = g[pcol].notna()
        if ok.any():
            out[g.index[ok]] = multipletests(g.loc[ok, pcol], method="fdr_bh")[1]
    return out


def main() -> None:
    d = pd.read_csv(SRC)
    d = d[d["condition"].isin(["turtle", "auv"])].copy()
    start = d[d.metric_name.isin(GROUPS)].groupby(["metric_name", "condition"])["start"].mean().unstack()
    used = [g for g in GROUPS if (start.loc[g] >= SPARSE).all()]
    metrics = ["all_detections"] + used

    t1 = check_pass_order(d, metrics)
    for p in ("p_delta_trend", "p_start_trend", "p_lag1"):
        t1[p + "_fdr"] = bh(t1, p, ["condition"])
    t2 = check_duration(d, metrics)
    for c in ("turtle", "auv"):
        t2[f"{c}_p_fdr"] = np.nan
    t2["pooled_p_duration_fdr"] = np.nan
    fam = t2["metric"].isin(GROUPS)
    for col in ("turtle_p", "auv_p", "pooled_p_duration"):
        ok = fam & t2[col].notna()
        t2.loc[ok, col + "_fdr"] = multipletests(t2.loc[ok, col], method="fdr_bh")[1]

    OUT.mkdir(parents=True, exist_ok=True)
    t1.to_csv(OUT / "1_pass_order.csv", index=False)
    t2.to_csv(OUT / "2_duration.csv", index=False)
    start.assign(used=[g in used for g in start.index]).to_csv(OUT / "groups_used.csv")
    pd.set_option("display.width", 250)
    print("groups used:", used)
    print(t1.round(3).to_string(index=False))
    print(t2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
