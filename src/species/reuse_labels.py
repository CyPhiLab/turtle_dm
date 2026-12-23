"""
Label a new crop set (e.g. diver clips cut with a 40 s buffer, or control
clips drawn from other periods) without relabelling crops that already have a
label.

A crop id is <video>_f<frame>_d<det>, so the same fish detection gets the
same id in any work dir.  "prepare" splits a new work dir's crops into those
already labelled in --src (reused as they are) and the rest, which are linked
into a separate to-label work dir for contact_sheets / label_with_claude
(same frozen prompt and model).  "assemble" writes the new work dir's
labels/crop_labels.csv and track_labels.csv from both, recording where each
label came from (label_source = reused | new).

    python -m src.species.reuse_labels prepare --src species_work/gp4 \\
        --new species_work/gp4_diver40 --tolabel species_work/gp4_diver40_tolabel
    python -m src.species.contact_sheets --work species_work/gp4_diver40_tolabel
    python -m src.species.label_with_claude --work species_work/gp4_diver40_tolabel
    python -m src.species.reuse_labels assemble --src species_work/gp4 \\
        --new species_work/gp4_diver40 --tolabel species_work/gp4_diver40_tolabel
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

from src.species.label_with_claude import load_species
from src.species.merge_labels import crop_labels, track_labels

LABEL_COLS = ["crop_id", "code", "confidence", "group"]


def prepare(src: Path, new: Path, tolabel: Path) -> None:
    old = pd.read_csv(src / "labels" / "crop_labels.csv", usecols=LABEL_COLS)
    man = pd.read_csv(new / "crops" / "manifest.csv")
    need = man[~man["crop_id"].isin(set(old["crop_id"]))]
    (tolabel / "crops").mkdir(parents=True, exist_ok=True)
    for cid in need["crop_id"].unique():
        dst = tolabel / "crops" / f"{cid}.png"
        if not dst.exists():
            os.symlink((new / "crops" / f"{cid}.png").resolve(), dst)
    need.to_csv(tolabel / "crops" / "manifest.csv", index=False)
    n_all, n_need = man["crop_id"].nunique(), need["crop_id"].nunique()
    print(f"{n_all} crops in {new}: {n_all - n_need} already labelled in {src}, "
          f"{n_need} to label in {tolabel}")


def assemble(src: Path, new: Path, tolabel: Path) -> None:
    old = (pd.read_csv(src / "labels" / "crop_labels.csv", usecols=LABEL_COLS)
             .drop_duplicates("crop_id"))
    man = pd.read_csv(new / "crops" / "manifest.csv")
    reused = man.merge(old, on="crop_id").assign(label_source="reused")
    parts = [reused]
    if (tolabel / "sheets" / "index.csv").exists():
        fresh = crop_labels(tolabel, load_species())[LABEL_COLS].drop_duplicates("crop_id")
        parts.append(man.merge(fresh, on="crop_id").assign(label_source="new"))
    crops = pd.concat(parts, ignore_index=True)
    missing = set(man["crop_id"]) - set(crops["crop_id"])
    (new / "labels").mkdir(exist_ok=True)
    crops.to_csv(new / "labels" / "crop_labels.csv", index=False)
    tracks = track_labels(crops)
    tracks.to_csv(new / "labels" / "track_labels.csv", index=False)
    print(f"{len(crops)} crop rows ({(crops.label_source == 'reused').sum()} reused, "
          f"{(crops.label_source == 'new').sum()} new); {len(missing)} crops without "
          f"a label; {len(tracks)} tracks")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "assemble"])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--tolabel", type=Path, required=True)
    a = ap.parse_args()
    (prepare if a.step == "prepare" else assemble)(a.src, a.new, a.tolabel)


if __name__ == "__main__":
    main()
