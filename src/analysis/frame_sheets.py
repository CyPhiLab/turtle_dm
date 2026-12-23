"""
Contact sheets of video frames at given times, for eyeballing footage.

Each sheet is a grid of frames from one video, each tile stamped with the
video id, time (s) and, if a detections CSV is given, the SAM3 fish count in
that frame.  Times are in the video's own clock; to show the GP4 frame that
matches a GP1 time, pass --lag (GP4 minus GP1, config/gp4_clock_lag.csv),
which is ADDED to the requested times before reading GP4.

    python -m src.analysis.frame_sheets --video GX140534.MP4 \
        --times 80:200:10 --out sheet.jpg --det data/GP1/GX140534
    python -m src.analysis.frame_sheets --video GX140534.MP4 --times 130 \
        --single --out-dir frames/   # full-resolution single frames

--times takes start:stop:step (stop inclusive) and/or single values,
comma separated.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def parse_times(spec: str) -> list[float]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if ":" in part:
            a, b, s = (float(x) for x in part.split(":"))
            out += list(np.arange(a, b + 1e-6, s))
        elif part:
            out.append(float(part))
    return out


def load_counts(det_dir: Path | None) -> dict[int, int]:
    if det_dir is None:
        return {}
    csv = det_dir / "fish_detections.csv" if det_dir.is_dir() else det_dir
    df = pd.read_csv(csv, usecols=["frame_ID", "fish_count"])
    fr = df["frame_ID"].str.extract(r"(\d+)")[0].astype(int)
    return dict(zip(fr, df["fish_count"]))


def grab(cap, t: float, fps: float):
    idx = int(round(t * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    return idx, (img if ok else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--times", required=True)
    ap.add_argument("--lag", type=float, default=0.0,
                    help="seconds added to every time before reading")
    ap.add_argument("--det", type=Path, default=None,
                    help="detections dir/CSV (native frame numbers)")
    ap.add_argument("--out", type=Path, help="sheet path (grid mode)")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile-w", type=int, default=960)
    ap.add_argument("--title", default="")
    ap.add_argument("--single", action="store_true",
                    help="write each frame separately (--out-dir)")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--single-w", type=int, default=1920)
    args = ap.parse_args(argv)

    times = parse_times(args.times)
    counts = load_counts(args.det)
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    nfr = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    vid = re.sub(r"\.MP4$", "", args.video.name, flags=re.I)
    tiles = []
    for t in times:
        tt = t + args.lag
        if tt < 0 or tt * fps >= nfr:
            img = None
            idx = -1
        else:
            idx, img = grab(cap, tt, fps)
        n = counts.get(idx, "-")
        lab = f"{vid} t={t:.0f}s" + (f" (+{args.lag:.2f})" if args.lag else "") + f"  n={n}"
        w = args.single_w if args.single else args.tile_w
        h = int(w * 9 / 16)
        if img is None:
            img = np.zeros((h, w, 3), np.uint8)
        else:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        s = w / 960
        cv2.putText(img, lab, (int(10 * s), int(40 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1 * s, (0, 0, 0), int(6 * s))
        cv2.putText(img, lab, (int(10 * s), int(40 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1 * s, (0, 255, 255), int(2 * s))
        if args.single:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.out_dir / f"{vid}_{t:07.1f}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        else:
            tiles.append(img)
    cap.release()
    if args.single:
        return
    h, w = tiles[0].shape[:2]
    rows = int(np.ceil(len(tiles) / args.cols))
    sheet = np.zeros((rows * h + (40 if args.title else 0), args.cols * w, 3), np.uint8)
    y0 = 40 if args.title else 0
    if args.title:
        cv2.putText(sheet, args.title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, args.cols)
        sheet[y0 + r * h:y0 + (r + 1) * h, c * w:(c + 1) * w] = tile
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{args.out}  fps={fps:.3f}  frames={nfr:.0f}  tiles={len(tiles)}")


if __name__ == "__main__":
    main()
