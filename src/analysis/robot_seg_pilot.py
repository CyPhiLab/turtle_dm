"""
GP1 robot segmentation pilot: SAM3 text prompts on the robot passes.

Plan: src/analysis/SESSION_FID_PLAN.md, section 2.  The detector is the SAM3
image model used for the fish counts (src/species/sam3_detect.py), with the
text prompts below instead of "fish".  Each frame's image features are
computed once and every prompt is run on them.

For every frame of the requested windows and every prompt, the top
--keep masks with score >= --min-score are written (rank, score, mask area in
pixels, mask centroid, box).  No cutoff is applied beyond that: the pilot
picks each prompt's cutoff afterwards against the hand-marked frames.

Windows are in each video's own seconds.  The default is the pilot set
(T1, T2, T4, A1, A2, A3 with 30 s buffers), merged per video:
    GX100534 390-705, GX110534 180-300, GX180534 225-500.

    python -m src.analysis.robot_seg_pilot --video GX100534 --t0 390 --t1 705
Writes species_work/robot_seg/<video>_<t0>_<t1>.csv (resumes).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import cv2
import numpy as np

from src.species.sam3_detect import _load_model

PROMPTS = ["underwater robot", "robotic sea turtle", "sea turtle",
           "yellow underwater vehicle", "scuba diver", "remotely operated vehicle"]
VIDEO_DIR = Path.home() / "usvi_video" / "2024-11-15" / "GoPro1"
OUT = Path(__file__).parent.parent.parent / "species_work" / "robot_seg"
FPS = 30000 / 1001
COLS = ["video", "frame", "t", "prompt", "rank", "score", "area", "cx", "cy",
        "x0", "y0", "x1", "y1"]


def _np(t):
    if not hasattr(t, "cpu"):
        return np.asarray(t)
    t = t.cpu()
    return (t.float() if t.is_floating_point() else t).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--t1", type=float, required=True)
    ap.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    ap.add_argument("--step", type=int, default=1, help="process every n-th frame")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    import torch
    from PIL import Image

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.video}_{int(a.t0)}_{int(a.t1)}.csv"
    done = set()
    if path.exists():
        with open(path) as fh:
            done = {int(r["frame"]) for r in csv.DictReader(fh)}
    f0, f1 = int(np.floor(a.t0 * FPS)), int(np.ceil(a.t1 * FPS))

    proc = _load_model()
    proc.confidence_threshold = a.min_score
    cap = cv2.VideoCapture(str(a.video_dir / f"{a.video}.MP4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    new = not path.exists()
    fh = open(path, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(COLS)
    tic, n = time.time(), 0
    for fr in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        if (fr - f0) % a.step or fr in done:
            continue
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        rows = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = proc.set_image(pil)
            for p in PROMPTS:
                out = proc.set_text_prompt(prompt=p, state=state)
                scores = _np(out["scores"]).reshape(-1)
                if scores.size == 0:
                    rows.append([a.video, fr, round(fr / FPS, 3), p, 0] + [""] * 8)
                    continue
                masks, boxes = _np(out["masks"]), _np(out["boxes"])
                for rank, i in enumerate(np.argsort(-scores)[:a.keep], start=1):
                    m = np.squeeze(masks[i]).astype(np.uint8)
                    mo = cv2.moments(m)
                    cx, cy = ((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"])
                              if mo["m00"] else (np.nan, np.nan))
                    b = boxes[i]
                    rows.append([a.video, fr, round(fr / FPS, 3), p, rank,
                                 round(float(scores[i]), 4), int(m.sum()),
                                 round(cx, 1), round(cy, 1)] + [round(float(v), 1) for v in b])
        w.writerows(rows)
        n += 1
        if n % 200 == 0:
            fh.flush()
            print(f"{a.video} frame {fr}/{f1}  {n / (time.time() - tic):.2f} frames/s", flush=True)
    fh.close()
    print("done", a.video, n, "frames")


if __name__ == "__main__":
    main()
