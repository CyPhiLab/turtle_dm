"""
Tile fish crops into numbered contact sheets for labelling.

Each sheet is a grid (default 4 x 4) of crops, numbered 1..N left to right, top
to bottom.  Small grey triangles on every cell edge point at the centre, where
the target fish is.  Crops are shuffled with a fixed seed before tiling so each
sheet mixes conditions and the labeller cannot infer the condition from the
sheet's neighbours.

Outputs, under --out:
    sheets/sheet_0001.png ...
    sheets/index.csv          sheet, cell, crop_id

Usage:
    python -m src.species.contact_sheets --work species_work/gp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LABEL_H = 34  # pixels reserved above each crop for its number


def _cell(img: np.ndarray, number: int, size: int) -> np.ndarray:
    crop = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA
                      if img.shape[0] > size else cv2.INTER_CUBIC)
    cell = np.full((size + LABEL_H, size, 3), 255, dtype=np.uint8)
    cell[LABEL_H:] = crop
    cv2.putText(cell, str(number), (8, LABEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 0), 2, cv2.LINE_AA)
    # Edge triangles pointing at the crop centre.
    c, t = size // 2, max(8, size // 32)
    grey = (160, 160, 160)
    o = LABEL_H
    for pts in (
        [(c - t, o), (c + t, o), (c, o + t)],                         # top
        [(c - t, o + size - 1), (c + t, o + size - 1), (c, o + size - 1 - t)],  # bottom
        [(0, o + c - t), (0, o + c + t), (t, o + c)],                 # left
        [(size - 1, o + c - t), (size - 1, o + c + t), (size - 1 - t, o + c)],  # right
    ):
        cv2.fillPoly(cell, [np.array(pts, dtype=np.int32)], grey)
    return cell


def build_sheets(work: Path, grid: int = 4, cell_px: int = 360, seed: int = 0) -> pd.DataFrame:
    crops_dir = work / "crops"
    sheets_dir = work / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(crops_dir / "manifest.csv")
    # A crop in the buffer shared by two windows is listed once per window but
    # is one image: put it on a sheet once.
    order = manifest["crop_id"].drop_duplicates().sample(frac=1.0, random_state=seed).tolist()

    per_sheet = grid * grid
    gap = 6
    rows = []
    for s, start in enumerate(range(0, len(order), per_sheet), start=1):
        ids = order[start:start + per_sheet]
        ch, cw = cell_px + LABEL_H, cell_px
        sheet = np.full((grid * ch + (grid + 1) * gap, grid * cw + (grid + 1) * gap, 3),
                        255, dtype=np.uint8)
        for n, crop_id in enumerate(ids, start=1):
            img = cv2.imread(str(crops_dir / f"{crop_id}.png"))
            r, c = divmod(n - 1, grid)
            y0, x0 = gap + r * (ch + gap), gap + c * (cw + gap)
            sheet[y0:y0 + ch, x0:x0 + cw] = _cell(img, n, cell_px)
            rows.append(dict(sheet=f"sheet_{s:04d}", cell=n, crop_id=crop_id))
        cv2.imwrite(str(sheets_dir / f"sheet_{s:04d}.png"), sheet)

    index = pd.DataFrame(rows)
    index.to_csv(sheets_dir / "index.csv", index=False)
    print(f"{index['sheet'].nunique()} sheets ({len(index)} crops) in {sheets_dir}")
    return index


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True,
                   help="Work directory written by extract_crops (contains crops/).")
    p.add_argument("--grid", type=int, default=4,
                   help="Cells per side. Sheets are downscaled before Claude sees "
                        "them, so keep this at 4 or below.")
    p.add_argument("--cell-px", type=int, default=360)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    build_sheets(a.work, a.grid, a.cell_px, a.seed)


if __name__ == "__main__":
    main()
