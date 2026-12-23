"""
SAM3 fish detection on a second camera (GoPro 4), in the GoPro 1 CSV format.

Detection logic follows the script used for data/GP1 (infer_local.py, May
2026): SAM3 image model (facebook/sam3), text prompt "fish", a score cutoff,
and the white/large-object filter (mask mean grey > 200 and box wider than 6%
of the frame).  Centroids come from mask moments; size is bounding-box area.

The GP1 environment no longer exists and the rebuilt one does not reproduce
data/GP1 exactly.  infer_local.py states a 0.40 cutoff, but Sam3Processor
silently drops scores below 0.5.  On 300 GP1 frames (GX100534, T1 window) a
cutoff of 0.30 with that internal filter disabled gives 32.3 detections per
frame against 32.4 in data/GP1 (82% of detections matched within 10 px), so
0.30 is the default here.

Differences from the GP1 run, which do not change the detector:
  * frames are decoded straight from the MP4 instead of from extracted JPGs;
  * only frames inside the transect windows (plus a buffer) are processed,
    unless --all-frames is given;
  * an annotated QC image is saved every --qc-every frames, not every frame.

Rows are written per native video frame, as in data/GP1 (frame_0000 is the
first frame of the file).  The window frame range is taken generously
(floor(t0 * 29.97) - 1 .. ceil(t1 * 30) + 1) so it covers both the 30 fps
convention of the analysis code and the real 29.97 fps.

The script resumes: frames already present in fish_detections.csv are skipped.

Usage (one video per call, so a SLURM array can split the work):
    python -m src.species.sam3_detect --video-dir /path/to/GoPro4 \\
        --out data/GP4 --video GX100407 \\
        --time-offset-file config/gp4_clock_lag.csv \\
        --conditions turtle auv control diver \\
        --rename 534:407 --rename 533:406
    python -m src.species.sam3_detect ... --list-videos   # print videos needed
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import cv2
import numpy as np

from src.species.extract_crops import CONDITIONS, _map_id, _windows, load_offsets

# ── Settings copied from infer_local.py (GP1) ────────────────────────────────
FISH_PROMPT = "fish"
CONF_THRESH = 0.30   # see module docstring; infer_local.py said 0.40
WHITE_THRESH = 200
WHITE_SIZE_FRAC = 0.06


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/GP4"))
    p.add_argument("--video", help="This camera's video id to process (e.g. GX100407).")
    p.add_argument("--conditions", nargs="+", default=["turtle", "auv", "control"],
                   choices=sorted(CONDITIONS))
    p.add_argument("--rename", action="append", default=None, metavar="OLD:NEW")
    p.add_argument("--time-offset", type=float, default=0.0)
    p.add_argument("--time-offset-file", type=Path, default=None)
    p.add_argument("--buffer-s", type=float, default=30.0)
    p.add_argument("--qc-dir", type=Path, default=Path("species_work/gp4_sam3_qc"))
    p.add_argument("--qc-every", type=int, default=900)
    p.add_argument("--conf-thresh", type=float, default=CONF_THRESH,
                   help="Score cutoff (default 0.30; see module docstring).")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (benchmarking).")
    p.add_argument("--list-videos", action="store_true")
    p.add_argument("--all-frames", action="store_true",
                   help="Process every frame of --video, not only the condition windows "
                        "(for session-wide counts and controls drawn from other periods).")
    return p.parse_args()


def frame_ranges(a) -> dict[str, list[tuple[int, int]]]:
    """Map this camera's video id -> merged, inclusive native-frame ranges."""
    renames = [tuple(r.split(":", 1)) for r in (a.rename or ["534:407"])]
    offsets = load_offsets(a.time_offset_file)
    out: dict[str, list[tuple[int, int]]] = {}
    for _, _, _, gp1_vid, t0, t1 in _windows(a.conditions, a.buffer_s, a.time_offset, offsets):
        f0 = max(0, math.floor(t0 * 29.97) - 1)
        f1 = math.ceil(t1 * 30.0) + 1
        out.setdefault(_map_id(gp1_vid, renames), []).append((f0, f1))
    for vid, rs in out.items():
        rs.sort()
        merged = [list(rs[0])]
        for s, e in rs[1:]:
            if s <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        out[vid] = [tuple(r) for r in merged]
    return out


# ── Filters and per-frame inference (verbatim logic from infer_local.py) ──────

def _is_white_large(mask: np.ndarray, box: np.ndarray, image_bgr: np.ndarray) -> bool:
    frame_w = image_bgr.shape[1]
    bbox_w = float(box[2]) - float(box[0])
    if bbox_w <= WHITE_SIZE_FRAC * frame_w:
        return False
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    masked_pixels = gray[mask.astype(bool)]
    if masked_pixels.size == 0:
        return False
    return float(masked_pixels.mean()) > WHITE_THRESH


def _process_frame(image_bgr: np.ndarray, processor, conf_thresh: float = CONF_THRESH,
                   precision: str = "fp32") -> list[dict]:
    import torch
    from PIL import Image
    image_pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    # Without an autocast context the current SAM3 trunk fails with a bf16/fp32
    # dtype mismatch.  float32 is what the May 2026 infer_local.py used (and
    # matches GP1 mask areas); bfloat16 is what the SAM3 examples use.
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[precision]
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        state = processor.set_image(image_pil)
        output = processor.set_text_prompt(state=state, prompt=FISH_PROMPT)
    masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
    def _np(t):  # bf16 tensors cannot go straight to numpy
        if not hasattr(t, "cpu"):
            return t
        t = t.cpu()
        return (t.float() if t.is_floating_point() else t).numpy()
    masks, boxes, scores = _np(masks), _np(boxes), _np(scores)

    kept = []
    for mask, box, score in zip(masks, boxes, scores):
        mask = np.squeeze(mask)
        if float(score) < conf_thresh:
            continue
        if _is_white_large(mask, box, image_bgr):
            continue
        m = cv2.moments(mask.astype(np.uint8))
        if m["m00"] == 0:
            continue
        kept.append({
            "centroid": (m["m10"] / m["m00"], m["m01"] / m["m00"]),
            "bbox_area": int((box[2] - box[0]) * (box[3] - box[1])),
            "segmentation": mask.astype(bool),
        })
    return kept


def _draw(image_bgr: np.ndarray, dets: list[dict]) -> np.ndarray:
    overlay = image_bgr.copy()
    rng = np.random.default_rng(42)
    for d in dets:
        colour = rng.integers(50, 230, size=3).tolist()
        m = d["segmentation"]
        overlay[m] = (overlay[m].astype(float) * 0.5 + np.array(colour) * 0.5).astype(np.uint8)
        cx, cy = int(d["centroid"][0]), int(d["centroid"][1])
        cv2.circle(overlay, (cx, cy), 6, (0, 255, 0), -1)
        cv2.circle(overlay, (cx, cy), 7, (0, 0, 0), 1)
    return overlay


def _load_model():
    # Same pkg_resources guard as infer_local.py.
    try:
        import pkg_resources  # noqa: F401
    except Exception:
        stub = types.ModuleType("pkg_resources")
        stub.require = lambda *a, **kw: None
        stub.get_distribution = lambda *a, **kw: None
        sys.modules["pkg_resources"] = stub
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    proc = Sam3Processor(build_sam3_image_model())
    # Sam3Processor drops scores below its own confidence_threshold (0.5 by
    # default) before we see them; main() sets it just under --conf-thresh so
    # the cutoff applied is the one passed on the command line.
    return proc


def main() -> None:
    a = _parse_args()
    ranges = frame_ranges(a)
    if a.list_videos:
        for vid, rs in sorted(ranges.items()):
            print(vid, sum(e - s + 1 for s, e in rs), "frames", rs)
        return
    if a.all_frames and a.video:
        ranges[a.video] = [(0, 10**9)]   # clipped to the video length below
    if a.video not in ranges:
        sys.exit(f"{a.video} is not used by conditions {a.conditions}")

    mp4 = next((a.video_dir / f"{a.video}.{ext}" for ext in ("MP4", "mp4")
                if (a.video_dir / f"{a.video}.{ext}").exists()), None)
    if mp4 is None:
        sys.exit(f"no video file for {a.video} in {a.video_dir}")

    out_dir = a.out / a.video
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "fish_detections.csv"
    qc_dir = a.qc_dir / a.video
    qc_dir.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    have_header = False
    if out_csv.exists():
        with open(out_csv) as fh:
            rows = list(csv.reader(fh))
        have_header = bool(rows)
        done = {int(r[0].split("_")[1]) for r in rows[1:] if r}

    cap = cv2.VideoCapture(str(mp4))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    todo = [(s, min(e, n_video - 1)) for s, e in ranges[a.video] if s < n_video]
    n_todo = sum(1 for s, e in todo for f in range(s, e + 1) if f not in done)
    print(f"{a.video}: ranges {todo}, {n_todo} frames to do, {len(done)} already done", flush=True)

    processor = _load_model()
    processor.confidence_threshold = a.conf_thresh - 1e-6
    t_start, n = time.time(), 0
    with open(out_csv, "a", newline="") as fh:
        w = csv.writer(fh)
        for s, e in todo:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s)
            pos = s
            for f in range(s, e + 1):
                ok, img = cap.read()
                if pos != f:
                    raise RuntimeError("frame position out of sync")
                pos += 1
                if not ok:
                    print(f"  could not decode frame {f}", flush=True)
                    continue
                if f in done:
                    continue
                dets = _process_frame(img, processor, a.conf_thresh, a.precision)
                cols = []
                for d in dets:
                    cx, cy = d["centroid"]
                    cols.extend([f"({cx:.1f},{cy:.1f})", d["bbox_area"]])
                if not have_header:  # GP1 header is sized by the first frame
                    hdr = ["frame_ID", "fish_count"]
                    for i in range(len(dets)):
                        hdr += [f"fish_location_{i + 1}", f"fish_size_px_{i + 1}"]
                    w.writerow(hdr)
                    have_header = True
                w.writerow([f"frame_{f:04d}", len(dets)] + cols)
                if a.qc_every and f % a.qc_every == 0:
                    cv2.imwrite(str(qc_dir / f"frame_{f:05d}.jpg"), _draw(img, dets),
                                [cv2.IMWRITE_JPEG_QUALITY, 80])
                n += 1
                if n % 200 == 0:
                    fh.flush()
                    el = time.time() - t_start
                    print(f"  {n}/{n_todo} frames, {el / n:.3f} s/frame, "
                          f"ETA {(n_todo - n) * el / n / 3600:.2f} h", flush=True)
                if a.max_frames and n >= a.max_frames:
                    print(f"stopped after {n} frames, {(time.time() - t_start) / n:.3f} s/frame")
                    return
    print(f"{a.video}: done, {n} frames in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
