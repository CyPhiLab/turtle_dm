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

    python -m src.species.merge_labels --work species_work/gp4 \\
        --score rater_a.csv rater_b.csv
        validation/agreement_summary.csv  model vs each rater and rater vs rater:
                                        unweighted and design-weighted accuracy (95%
                                        stratified bootstrap CI), Cohen's kappa,
                                        exact / compatible / conflict fractions
        validation/agreement.csv        per-class precision / recall (unweighted)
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


def _kappa(a: pd.Series, b: pd.Series, w: pd.Series | None = None) -> float:
    """Cohen's kappa from the (optionally weighted) confusion matrix."""
    cats = sorted(set(a) | set(b))
    w = pd.Series(1.0, index=a.index) if w is None else w
    m = (pd.DataFrame({"a": a.values, "b": b.values, "w": w.values})
         .pivot_table(index="a", columns="b", values="w", aggfunc="sum", fill_value=0)
         .reindex(index=cats, columns=cats, fill_value=0).to_numpy())
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def _wacc(hit: pd.Series, w: pd.Series) -> float:
    return float((hit * w).sum() / w.sum())


def _boot_wacc(hit: pd.Series, w: pd.Series, strata: pd.Series, draws: int = 2000,
               seed: int = 0) -> tuple[float, float]:
    """95% interval for weighted accuracy, resampling crops within each model-code
    stratum.  The weight is constant within a stratum, so a with-replacement
    resample of a stratum's n crops only changes its number of hits, which is
    Binomial(n, observed hit rate); that is what is drawn."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"hit": hit.values, "w": w.values, "s": strata.values}).groupby("s")
    n = g.size().to_numpy()
    p = g["hit"].mean().to_numpy()
    wc = g["w"].first().to_numpy()
    k = rng.binomial(n[None, :], p[None, :], size=(draws, len(n)))
    acc = (k * wc).sum(1) / (n * wc).sum()
    lo, hi = np.quantile(acc, [0.025, 0.975])
    return float(lo), float(hi)


def _covers(related: dict[str, list[str]]):
    """covers(a, b): code a includes code b (a family-level code and one of its
    species, or a family-level code whose species include all of b's)."""
    def covers(a: str, b: str) -> bool:
        ra, rb = set(related.get(a, [])), set(related.get(b, []))
        return b in ra or (bool(rb) and rb <= ra)
    return covers


def _match(a: pd.Series, b: pd.Series, covers) -> pd.Series:
    """exact / compatible (one code covers the other) / conflict."""
    return pd.Series(np.where(a.values == b.values, "exact",
                              np.where([covers(x, y) or covers(y, x) for x, y in zip(a, b)],
                                       "compatible", "conflict")), index=a.index)


def _read_rater(path: Path, valid: set[str]) -> tuple[str, pd.DataFrame, dict]:
    ex = pd.read_csv(path, dtype={"expert_code": str})
    rater = str(ex["rater"].dropna().iloc[0]) if "rater" in ex and ex["rater"].notna().any() \
        else path.stem
    code = ex["expert_code"].fillna("").astype(str).str.strip()
    skipped = int((code == "").sum())
    bad = ex.loc[(code != "") & ~code.isin(valid), "expert_code"]
    if len(bad):
        print(f"warning: {rater}: {len(bad)} codes not in the species list, excluded: "
              f"{sorted(bad.unique())}")
    keep = (code != "") & code.isin(valid)
    out = pd.DataFrame({"crop_id": ex.loc[keep, "crop_id"].astype(str),
                        "expert_code": code[keep]})
    return rater, out, dict(rows=len(ex), skipped=skipped, not_in_list=len(bad))


def score(work: Path, crops: pd.DataFrame, expert_csvs: list[Path],
          species: pd.DataFrame, draws: int = 2000) -> None:
    """Model vs each rater, and rater vs rater, on the validation sample.

    The sample is stratified by model code with at least 5 crops per code, so
    rare codes are oversampled.  Each crop gets the design weight
        w(c) = (share of all crops with model code c) / (share of the sample with code c)
    (sample = every crop in validation/expert_labels.csv).  Weighted accuracy and
    kappa (from the weighted confusion matrix) estimate agreement over all crops;
    unweighted numbers describe the sample.  Per-code precision and recall are
    unweighted.
    """
    from src.species.labeling_page import _related

    c2g = _code_to_group(species)
    covers = _covers(_related(species))
    model = crops.drop_duplicates("crop_id")[["crop_id", "code", "group"]].copy()
    model["crop_id"] = model["crop_id"].astype(str)
    sample = pd.read_csv(work / "validation" / "expert_labels.csv")["crop_id"].astype(str)
    samp = model[model["crop_id"].isin(set(sample))]
    if len(samp) != sample.nunique():
        print(f"warning: {sample.nunique() - len(samp)} sample crops have no model label")
    weight = (model["code"].value_counts(normalize=True) /
              samp["code"].value_counts(normalize=True)).rename("w")
    model = model.merge(weight, left_on="code", right_index=True)

    raters, summary, rows = {}, [], []
    for path in expert_csvs:
        name, ex, counts = _read_rater(Path(path), set(c2g))
        if name in raters:
            name = f"{name}_{Path(path).stem}"
        df = ex.merge(model, on="crop_id")
        df["expert_group"] = df["expert_code"].map(c2g)
        raters[name] = df
        print(f"\n== model vs {name}: {len(df)} crops scored, {counts['skipped']} skipped "
              f"(blank), {counts['not_in_list']} not in list, of {counts['rows']} rows")
        for level, mc, ec in [("species", "code", "expert_code"), ("group", "group", "expert_group")]:
            hit = (df[mc] == df[ec]).astype(float)
            lo, hi = _boot_wacc(hit, df["w"], df["code"], draws)
            r = dict(comparison=f"model vs {name}", level=level, n=len(df),
                     skipped=counts["skipped"], accuracy=hit.mean(),
                     weighted_accuracy=_wacc(hit, df["w"]), weighted_ci_low=lo,
                     weighted_ci_high=hi, kappa=_kappa(df[ec], df[mc]),
                     weighted_kappa=_kappa(df[ec], df[mc], df["w"]))
            if level == "species":
                m = _match(df[mc], df[ec], covers)
                for k in ("exact", "compatible", "conflict"):
                    r[f"frac_{k}"] = (m == k).mean()
                    r[f"weighted_frac_{k}"] = _wacc((m == k).astype(float), df["w"])
            summary.append(r)
            print(f"  {level:8s} accuracy {r['accuracy']:.3f}  weighted {r['weighted_accuracy']:.3f} "
                  f"(95% CI {lo:.3f}-{hi:.3f})  kappa {r['kappa']:.3f}  "
                  f"weighted kappa {r['weighted_kappa']:.3f}")
            if level == "species":
                print("           exact {frac_exact:.3f}  compatible {frac_compatible:.3f}  "
                      "conflict {frac_conflict:.3f}   (weighted: {weighted_frac_exact:.3f} / "
                      "{weighted_frac_compatible:.3f} / {weighted_frac_conflict:.3f})".format(**r))
            for cls in sorted(set(df[ec]) | set(df[mc])):
                tp = int(((df[mc] == cls) & (df[ec] == cls)).sum())
                n_model, n_expert = int((df[mc] == cls).sum()), int((df[ec] == cls).sum())
                rows.append(dict(rater=name, level=level, cls=cls, n_expert=n_expert,
                                 n_model=n_model,
                                 precision=tp / n_model if n_model else np.nan,
                                 recall=tp / n_expert if n_expert else np.nan))

    names = list(raters)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            j = raters[a].merge(raters[b][["crop_id", "expert_code", "expert_group"]],
                                on="crop_id", suffixes=("_a", "_b"))
            print(f"\n== {a} vs {b}: {len(j)} crops labelled by both")
            for level, ca, cb, mc in [("species", "expert_code_a", "expert_code_b", "code"),
                                      ("group", "expert_group_a", "expert_group_b", "group")]:
                hit = (j[ca] == j[cb]).astype(float)
                both = j[hit == 1]
                mhit = (both[mc] == both[ca]).astype(float)
                r = dict(comparison=f"{a} vs {b}", level=level, n=len(j),
                         accuracy=hit.mean(), weighted_accuracy=_wacc(hit, j["w"]),
                         kappa=_kappa(j[ca], j[cb]), weighted_kappa=_kappa(j[ca], j[cb], j["w"]),
                         n_raters_agree=len(both),
                         model_acc_where_raters_agree=mhit.mean() if len(both) else np.nan,
                         model_weighted_acc_where_raters_agree=_wacc(mhit, both["w"])
                         if len(both) else np.nan)
                if len(both):
                    r["model_wacc_ci_low"], r["model_wacc_ci_high"] = _boot_wacc(
                        mhit, both["w"], both["code"], draws)
                if level == "species":
                    m = _match(j[ca], j[cb], covers)
                    for k in ("exact", "compatible", "conflict"):
                        r[f"frac_{k}"] = (m == k).mean()
                summary.append(r)
                print(f"  {level:8s} raters agree {r['accuracy']:.3f} (weighted "
                      f"{r['weighted_accuracy']:.3f})  kappa {r['kappa']:.3f}  weighted kappa "
                      f"{r['weighted_kappa']:.3f}")
                if level == "species":
                    print("           exact {frac_exact:.3f}  compatible {frac_compatible:.3f}  "
                          "conflict {frac_conflict:.3f}".format(**r))
                if len(both):
                    print(f"           model on the {len(both)} crops where both agree: accuracy "
                          f"{r['model_acc_where_raters_agree']:.3f}, weighted "
                          f"{r['model_weighted_acc_where_raters_agree']:.3f} (95% CI "
                          f"{r['model_wacc_ci_low']:.3f}-{r['model_wacc_ci_high']:.3f})")

    vdir = work / "validation"
    pd.DataFrame(summary).to_csv(vdir / "agreement_summary.csv", index=False)
    pd.DataFrame(rows).to_csv(vdir / "agreement.csv", index=False)
    print(f"\nsummary: {vdir / 'agreement_summary.csv'}; per-class table (unweighted): "
          f"{vdir / 'agreement.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--make-validation", type=int, metavar="N")
    p.add_argument("--score", type=Path, nargs="+", metavar="RATER_CSV",
                   help="one CSV per rater, exported from the labelling page (or "
                        "expert_labels.csv); blank expert_code = skipped")
    p.add_argument("--draws", type=int, default=2000, help="bootstrap draws")
    a = p.parse_args()

    species = load_species()
    crops = crop_labels(a.work, species)
    if a.make_validation:
        make_validation(a.work, crops, a.make_validation)
        return
    if a.score:
        score(a.work, crops, a.score, species, a.draws)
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
