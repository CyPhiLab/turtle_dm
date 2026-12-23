"""
How much of the GoPro 4 frame does the vehicle or diver cover?

For the middle window (progress 0.375-0.625 of the buffered clip, as in the
paper) of every transect, one frame per second is segmented with SAM3 text
prompts ("underwater robot", "scuba diver" by default).  The covered fraction
is the area of the union of all masks above the score cutoff divided by the
frame area, per prompt and for both prompts together.

Buffers follow the paper's loader (30 s turtle/AUV/control, 40 s diver);
GP4 times use config/gp4_clock_lag.csv.  Control clips are included as a
false-positive check (no vehicle or diver should be found there).

    python -m src.species.occlusion --out species_work/occlusion
Writes <out>/occlusion_frames.csv (one row per frame) and QC overlays for
every frame with any mask in <out>/qc/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import cv2
import numpy as np
import pandas as pd

from src.species.extract_crops import load_offsets, _windows, _map_id
from src.species.sam3_detect import _load_model

# Same buffers as src/species/group_response.py (not imported: it needs
# statsmodels, which the SAM3 environment lacks).
DEFAULT_BUFFER = {"turtle": 30.0, "auv": 30.0, "control": 30.0, "diver": 40.0}


def frame_table(conditions, buffers, offsets, renames, csv_fps):
    """Every frame of each buffered clip with its progress (as group_response)."""
    pieces, rows = {}, []
    for cond in conditions:
        for win_id, c, k, gp1_vid, t0, t1 in _windows([cond], buffers[cond], 0.0, offsets):
            pieces.setdefault((win_id, c), []).append(
                (k, _map_id(gp1_vid, renames), int(t0 * csv_fps), int(t1 * csv_fps)))
    for (win_id, cond), ps in pieces.items():
        seq = [(k, v, f) for k, v, f0, f1 in sorted(ps) for f in range(f0, f1 + 1)]
        n = len(seq)
        rows += [(win_id, cond, k, v, f, i / (n - 1)) for i, (k, v, f) in enumerate(seq)]
    return pd.DataFrame(rows, columns=["transect_id", "condition", "piece", "video",
                                       "frame", "progress"])

PROMPTS = ["underwater robot", "scuba diver"]
DIRS = {"407": Path.home() / "usvi_video/2024-11-15/GoPro4",
        "406": Path.home() / "usvi_video/2024-11-14/GoPro4"}


def segment(processor, img_bgr, prompts):
    import torch
    from PIL import Image
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    out = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float32):
        state = processor.set_image(pil)
        for p in prompts:
            processor.reset_all_prompts(state)
            o = processor.set_text_prompt(state=state, prompt=p)
            m = o["masks"]
            s = o["scores"]
            m = m.cpu().numpy() if hasattr(m, "cpu") else np.asarray(m)
            s = s.float().cpu().numpy() if hasattr(s, "cpu") else np.asarray(s)
            m = m.reshape((-1,) + m.shape[-2:]).astype(bool) if m.size else \
                np.zeros((0,) + img_bgr.shape[:2], bool)
            out[p] = (m, s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("species_work/occlusion"))
    ap.add_argument("--conditions", nargs="+", default=["turtle", "auv", "diver", "control"])
    ap.add_argument("--prompts", nargs="+", default=PROMPTS)
    ap.add_argument("--score", type=float, default=0.5, help="mask score cutoff")
    ap.add_argument("--step-s", type=float, default=1.0)
    ap.add_argument("--csv-fps", type=float, default=29.97)
    a = ap.parse_args()

    ft = frame_table(a.conditions, DEFAULT_BUFFER, load_offsets(Path("config/gp4_clock_lag.csv")),
                     [("534", "407"), ("533", "406")], a.csv_fps)
    mid = ft[(ft["progress"] >= 0.375) & (ft["progress"] <= 0.625)]
    step = int(round(a.step_s * a.csv_fps))
    picks = []
    for tid, g in mid.groupby("transect_id", sort=False):
        picks.append(g.iloc[::step])
    picks = pd.concat(picks)
    print(f"{len(picks)} frames from {picks['transect_id'].nunique()} clips", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "qc").mkdir(exist_ok=True)
    out_csv = a.out / "occlusion_frames.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev["video"], prev["frame"]))
    processor = _load_model()
    processor.confidence_threshold = a.score
    rows = []
    for vid, g in picks.groupby("video"):
        cap = cv2.VideoCapture(str(DIRS[vid[-3:]] / f"{vid}.MP4"))
        for r in g.sort_values("frame").itertuples():
            if (vid, r.frame) in done:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, r.frame)
            ok, img = cap.read()
            if not ok:
                print(f"could not read {vid} {r.frame}")
                continue
            seg = segment(processor, img, a.prompts)
            npx = img.shape[0] * img.shape[1]
            row = dict(transect_id=r.transect_id, condition=r.condition, video=vid,
                       frame=r.frame, progress=r.progress)
            union = np.zeros(img.shape[:2], bool)
            for p, (m, s) in seg.items():
                u = m.any(0) if len(m) else np.zeros(img.shape[:2], bool)
                key = p.replace(" ", "_")
                row[f"frac_{key}"] = u.sum() / npx
                row[f"n_{key}"] = len(m)
                row[f"maxscore_{key}"] = float(s.max()) if len(s) else 0.0
                union |= u
            row["frac_any"] = union.sum() / npx
            rows.append(row)
            if union.any():
                ov = img.copy()
                ov[union] = (ov[union] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
                cv2.imwrite(str(a.out / "qc" / f"{r.transect_id}_{vid}_{r.frame:06d}.jpg"),
                            cv2.resize(ov, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if len(rows) % 100 == 0:
                print(f"  {len(rows)} frames", flush=True)
                pd.DataFrame(rows).to_csv(out_csv.with_suffix(".partial.csv"), index=False)
        cap.release()
    new = pd.DataFrame(rows)
    if out_csv.exists():
        new = pd.concat([pd.read_csv(out_csv), new], ignore_index=True)
    new.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(new)} frames)")


if __name__ == "__main__":
    main()
