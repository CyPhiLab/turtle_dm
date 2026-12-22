"""
Merge sheet labels, vote per track, count fish by group, and check against an expert.

Steps (each writes into --work):

    python -m src.species.merge_labels --work species_work/gp4
        labels/crop_labels.csv          one row per crop: code, confidence, group
        labels/track_labels.csv         confidence-weighted vote per track
        labels/per_frame_group_counts.csv
                                        detections per frame and functional group,
                                        for every transect window (tracks too short or
                                        too small to crop are counted as "unlabelled")

    python -m src.species.merge_labels --work species_work/gp4 --make-validation 250
        validation/expert_labels.csv    blank sheet for a fish expert (crop_id, expert_code)
        validation/crops/               copies of the sampled crops

    python -m src.species.merge_labels --work species_work/gp4 --score validation/expert_labels.csv
        validation/agreement.csv        per-class precision / recall, species and group level
                                        (overall accuracy and Cohen's kappa are printed)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.species.label_with_claude import load_species

WEIGHT = {"high": 3, "medium": 2, "low": 1}
EXTRA_GROUPS = {"unknown_fish": "unknown", "off_target": "off_target", "not_fish": "not_fish"}


def _code_to_group(species: pd.DataFrame) -> dict[str, str]:
    return {**dict(zip(species["code"], species["functional_group"])), **EXTRA_GROUPS}


def crop_labels(work: Path, species: pd.DataFrame) -> pd.DataFrame:
    index = pd.read_csv(work / "sheets" / "index.csv")
    rows = []
    for f in sorted((work / "labels").glob("sheet_*.json")):
        d = json.loads(f.read_text())
        for l in d["labels"]:
            rows.append(dict(sheet=d["sheet"], cell=l["cell"], code=l["code"],
                             confidence=l["confidence"]))
    lab = index.merge(pd.DataFrame(rows), on=["sheet", "cell"], how="inner")
    # One label per crop image. A crop in a buffer shared by two windows has one
    # manifest row per window; without this, older work dirs (which put such a
    # crop on two sheets) would give each of those rows two votes.
    lab = lab.drop_duplicates("crop_id")
    manifest = pd.read_csv(work / "crops" / "manifest.csv")
    lab = manifest.merge(lab, on="crop_id")
    lab["group"] = lab["code"].map(_code_to_group(species))
    return lab


def _vote(values: pd.Series, weights: pd.Series) -> tuple[str, float]:
    tally = weights.groupby(values).sum().sort_values(ascending=False)
    return tally.index[0], float(tally.iloc[0] / tally.sum())


def track_labels(crops: pd.DataFrame) -> pd.DataFrame:
    out = []
    for track, g in crops.groupby("track"):
        w = g["confidence"].map(WEIGHT)
        code, code_agree = _vote(g["code"], w)
        group, group_agree = _vote(g["group"], w)
        out.append(dict(track=track, window=g["window"].iat[0],
                        condition=g["condition"].iat[0], n_crops=len(g),
                        code=code, code_agreement=round(code_agree, 3),
                        group=group, group_agreement=round(group_agree, 3)))
    return pd.DataFrame(out)


def per_frame_group_counts(work: Path, tracks: pd.DataFrame) -> pd.DataFrame:
    t2g = dict(zip(tracks["track"], tracks["group"]))
    parts = []
    for f in sorted((work / "tracks").glob("*.csv")):
        d = pd.read_csv(f)
        d["group"] = d["track"].map(t2g).fillna("unlabelled")
        d = d[d["group"] != "not_fish"]
        parts.append(d.groupby(["window", "condition", "video", "frame", "group"])
                      .size().rename("count").reset_index())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def make_validation(work: Path, crops: pd.DataFrame, n: int, seed: int = 0) -> None:
    """Stratified sample by model label, with at least 5 crops per label where possible."""
    rng = np.random.default_rng(seed)
    crops = crops.drop_duplicates("crop_id")  # one row per crop image
    per_code = crops.groupby("code").size()
    alloc = np.maximum(5, np.round(n * per_code / per_code.sum())).astype(int)
    picks = []
    for code, k in alloc.items():
        ids = crops.loc[crops["code"] == code, "crop_id"].to_numpy()
        picks.extend(rng.choice(ids, size=min(k, len(ids)), replace=False))
    picks = list(rng.permutation(picks))

    vdir = work / "validation"
    (vdir / "crops").mkdir(parents=True, exist_ok=True)
    for cid in picks:
        shutil.copy(work / "crops" / f"{cid}.png", vdir / "crops" / f"{cid}.png")
    pd.DataFrame({"crop_id": picks, "expert_code": "", "notes": ""}).to_csv(
        vdir / "expert_labels.csv", index=False)
    print(f"{len(picks)} crops in {vdir}. The expert fills expert_code with codes from "
          f"config/species_list.csv, unknown_fish, off_target or not_fish, without seeing model labels.")


def _kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    m = pd.crosstab(a, b).reindex(index=cats, columns=cats, fill_value=0).to_numpy()
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def score(work: Path, crops: pd.DataFrame, expert_csv: Path, species: pd.DataFrame) -> None:
    ex = pd.read_csv(expert_csv).dropna(subset=["expert_code"])
    ex = ex[ex["expert_code"].astype(str).str.strip() != ""]
    df = ex.merge(crops[["crop_id", "code", "group"]].drop_duplicates("crop_id"), on="crop_id")
    df["expert_group"] = df["expert_code"].map(_code_to_group(species))
    unknown = df["expert_group"].isna()
    if unknown.any():
        print(f"warning: {unknown.sum()} expert codes not in species list: "
              f"{sorted(df.loc[unknown, 'expert_code'].unique())}")
        df = df[~unknown]

    rows = []
    for level, model_col, expert_col in [("species", "code", "expert_code"),
                                         ("group", "group", "expert_group")]:
        acc = float((df[model_col] == df[expert_col]).mean())
        kap = _kappa(df[expert_col], df[model_col])
        print(f"{level:8s} n={len(df)}  accuracy={acc:.3f}  Cohen's kappa={kap:.3f}")
        for cls in sorted(set(df[expert_col]) | set(df[model_col])):
            tp = int(((df[model_col] == cls) & (df[expert_col] == cls)).sum())
            n_model = int((df[model_col] == cls).sum())
            n_expert = int((df[expert_col] == cls).sum())
            rows.append(dict(level=level, cls=cls, n_expert=n_expert, n_model=n_model,
                             precision=tp / n_model if n_model else np.nan,
                             recall=tp / n_expert if n_expert else np.nan))
    out = work / "validation" / "agreement.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"per-class table: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--make-validation", type=int, metavar="N")
    p.add_argument("--score", type=Path, metavar="EXPERT_CSV")
    a = p.parse_args()

    species = load_species()
    crops = crop_labels(a.work, species)
    if a.make_validation:
        make_validation(a.work, crops, a.make_validation)
        return
    if a.score:
        score(a.work, crops, a.score, species)
        return

    crops.to_csv(a.work / "labels" / "crop_labels.csv", index=False)
    tracks = track_labels(crops)
    tracks.to_csv(a.work / "labels" / "track_labels.csv", index=False)
    counts = per_frame_group_counts(a.work, tracks)
    counts.to_csv(a.work / "labels" / "per_frame_group_counts.csv", index=False)
    print(f"{len(crops)} labelled crops, {len(tracks)} tracks")
    print(tracks.groupby(["condition", "group"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
