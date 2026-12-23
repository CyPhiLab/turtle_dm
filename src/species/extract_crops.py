"""
Cut fish crops from raw video for species labelling.

For every transect window (plus a buffer on each side) this script reads the
camera's SAM3 detections, removes duplicate masks, links detections into tracks,
picks a few frames per track and saves a square crop around each chosen fish.

Outputs, under --out:
    crops/<crop_id>.png     one crop per chosen detection
    crops/manifest.csv      crop_id, window, condition, video, frame, x, y, area, track
    tracks/<window>.csv     every detection in the window with its track id
                            (used later to turn track labels into per-frame
                            counts by functional group)

Usage (GoPro 4, the close-range camera):
    python -m src.species.extract_crops \\
        --video-dir   /path/to/GoPro4-turtle-dm \\
        --detections  data/GP4 \\
        --out         species_work/gp4 \\
        --conditions  turtle auv control

The transect times in config/transects.py refer to GoPro 1 videos.  Video IDs
are mapped to the other camera with --rename (default 534:407, the suffixes the
sound pipeline uses), and --time-offset shifts all times if the clocks differ.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import cv2
import numpy as np
import pandas as pd

from config.transects import (
    TURTLE_TRANSECTS, AUV_TRANSECTS, CONTROL_SEGMENTS,
    DIVER_TRANSECTS, SHARK_TRANSECTS,
)
from src.species.tracking import (
    read_detections, drop_duplicates, link_tracks, select_crop_frames,
)

CONDITIONS = {
    "turtle":  TURTLE_TRANSECTS,
    "auv":     AUV_TRANSECTS,
    "control": CONTROL_SEGMENTS,
    "diver":   DIVER_TRANSECTS,
    "shark":   SHARK_TRANSECTS,
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video-dir", type=Path, required=True,
                   help="Directory with the raw MP4s for this camera.")
    p.add_argument("--detections", type=Path, required=True,
                   help="Directory with <video_id>/fish_detections.csv for this camera.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--conditions", nargs="+", default=["turtle", "auv", "control"],
                   help=f"Any of {sorted(CONDITIONS)} or a condition from --segments-json.")
    p.add_argument("--segments-json", type=Path, default=None,
                   help="JSON {condition: [segments]} (config/transects.py format) whose "
                        "conditions are added to the built-in ones, e.g. drawn control clips.")
    p.add_argument("--rename", action="append", default=None, metavar="OLD:NEW",
                   help="Substring replacement mapping GoPro 1 video IDs to this "
                        "camera's IDs. Repeatable. Default: 534:407.")
    p.add_argument("--time-offset", type=float, default=0.0,
                   help="Seconds added to every transect time (this camera minus GoPro 1).")
    p.add_argument("--time-offset-file", type=Path, default=None,
                   help="CSV with columns gp1_video,lag_s_gp4_minus_gp1 giving a per-video "
                        "offset (e.g. config/gp4_clock_lag.csv). Overrides --time-offset; "
                        "every video used must be listed.")
    p.add_argument("--buffer-s", type=float, default=30.0,
                   help="Seconds before and after each window to include.")
    p.add_argument("--csv-fps", type=float, default=29.97,
                   help="Frame rate the detection CSV rows correspond to. The SAM3 CSVs "
                        "have one row per native GoPro frame (29.97 fps); 30 would read "
                        "a frame up to 0.7 s early by the end of a video and miss the fish.")
    p.add_argument("--min-track-len", type=int, default=5)
    p.add_argument("--crops-per-track", type=int, default=3)
    p.add_argument("--max-link-px", type=float, default=60.0)
    p.add_argument("--min-area", type=int, default=150,
                   help="Skip detections with a smaller mask (too small to identify).")
    p.add_argument("--crop-scale", type=float, default=5.0,
                   help="Crop side = crop_scale * sqrt(mask area), clamped to [96, 900] px.")
    return p.parse_args()


def register_segments(path: Path | None) -> None:
    """Add the conditions in a {condition: [segments]} JSON file to CONDITIONS."""
    if path is None:
        return
    import json
    for cond, segs in json.loads(Path(path).read_text()).items():
        if cond in CONDITIONS:
            raise ValueError(f"{cond!r} from {path} would replace a built-in condition")
        CONDITIONS[cond] = segs


def _map_id(video_id: str, renames: list[tuple[str, str]]) -> str:
    for old, new in renames:
        video_id = video_id.replace(old, new)
    return video_id


def _find_mp4(video_dir: Path, video_id: str) -> Path | None:
    for ext in ("MP4", "mp4"):
        p = video_dir / f"{video_id}.{ext}"
        if p.exists():
            return p
    return None


def _crop(frame: np.ndarray, x: float, y: float, side: int) -> np.ndarray:
    """Square crop centred on (x, y); areas outside the frame are padded black."""
    h, w = frame.shape[:2]
    half = side // 2
    x0, y0 = int(round(x)) - half, int(round(y)) - half
    out = np.zeros((side, side, 3), dtype=frame.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out


def load_offsets(path: Path | None) -> dict[str, float] | None:
    """Read a per-video clock offset table (GoPro 1 video id -> seconds)."""
    if path is None:
        return None
    t = pd.read_csv(path, comment="#")
    return dict(zip(t["gp1_video"], t["lag_s_gp4_minus_gp1"].astype(float)))


def _windows(conditions: list[str], buffer_s: float, offset: float,
             offsets: dict[str, float] | None = None):
    """Yield (window_id, condition, piece_index, video_id, t0, t1) per video piece.

    Times stay in seconds of the GoPro 1 video plus the offset for that video,
    i.e. seconds into the matching video of this camera.
    """
    for cond in conditions:
        for seg in CONDITIONS[cond]:
            n = len(seg["videos"])
            for k, (vid, s, e) in enumerate(zip(seg["videos"], seg["starts"], seg["ends"])):
                if offsets is not None:
                    if vid not in offsets:
                        raise KeyError(f"{vid} missing from --time-offset-file")
                    offset = offsets[vid]
                t0 = s + offset - (buffer_s if k == 0 else 0.0)
                t1 = e + offset + (buffer_s if k == n - 1 else 0.0)
                yield seg["id"], cond, k, vid, max(0.0, t0), t1


def _read_frames(mp4: Path, wanted: dict[int, list], csv_fps: float):
    """
    Decode the requested CSV frame indices from *mp4*.

    *wanted* maps CSV frame index -> list of payloads; yields (payload, image).
    Frames are read sequentially within each contiguous run, which is more
    reliable than seeking for every frame in HEVC GoPro files.
    """
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {mp4} (HEVC support missing?)")
    vfps = cap.get(cv2.CAP_PROP_FPS) or csv_fps
    to_video = {f: int(round(f / csv_fps * vfps)) for f in wanted}
    targets = sorted(set(to_video.values()))
    by_vframe: dict[int, list] = {}
    for f, vf in to_video.items():
        by_vframe.setdefault(vf, []).extend(wanted[f])

    pos = None
    for vf in targets:
        if pos is None or vf < pos or vf - pos > 300:
            cap.set(cv2.CAP_PROP_POS_FRAMES, vf)
            pos = vf
        while pos < vf:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if not ok:
            print(f"    could not decode frame {vf} of {mp4.name}")
            continue
        for payload in by_vframe[vf]:
            yield payload, img
    cap.release()


def main() -> None:
    a = _parse_args()
    register_segments(a.segments_json)
    unknown = set(a.conditions) - set(CONDITIONS)
    if unknown:
        sys.exit(f"unknown conditions {sorted(unknown)}")
    renames = [tuple(r.split(":", 1)) for r in (a.rename or ["534:407"])]
    crops_dir = a.out / "crops"
    tracks_dir = a.out / "tracks"
    crops_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    det_cache: dict[str, pd.DataFrame] = {}

    offsets = load_offsets(a.time_offset_file)
    for win_id, cond, k, gp1_vid, t0, t1 in _windows(a.conditions, a.buffer_s, a.time_offset, offsets):
        vid = _map_id(gp1_vid, renames)
        csv = a.detections / vid / "fish_detections.csv"
        mp4 = _find_mp4(a.video_dir, vid)
        if not csv.exists() or mp4 is None:
            print(f"skip {win_id} piece {k}: missing {'detections' if not csv.exists() else 'video'} for {vid}")
            continue
        if vid not in det_cache:
            det_cache[vid] = read_detections(csv)
        f0, f1 = int(t0 * a.csv_fps), int(t1 * a.csv_fps)
        all_dets = det_cache[vid]
        dets = all_dets[all_dets["frame"].between(f0, f1)]
        dets = drop_duplicates(dets)
        tracked = link_tracks(dets, max_link_px=a.max_link_px)
        tracked["track"] = [f"{win_id}_{k}_{t}" for t in tracked["track"]]
        tracked.assign(window=win_id, condition=cond, video=vid).to_csv(
            tracks_dir / f"{win_id}_{k}.csv", index=False)

        sel = select_crop_frames(tracked[tracked["area"] >= a.min_area],
                                 min_track_len=a.min_track_len,
                                 crops_per_track=a.crops_per_track)
        wanted: dict[int, list] = {}
        for _, r in sel.iterrows():
            wanted.setdefault(int(r.frame), []).append(r)

        n = 0
        for r, img in _read_frames(mp4, wanted, a.csv_fps):
            side = int(np.clip(a.crop_scale * np.sqrt(r.area), 96, 900))
            crop_id = f"{vid}_f{int(r.frame):06d}_d{int(r.det):03d}"
            cv2.imwrite(str(crops_dir / f"{crop_id}.png"), _crop(img, r.x, r.y, side))
            manifest.append(dict(crop_id=crop_id, window=win_id, condition=cond,
                                 video=vid, frame=int(r.frame), x=r.x, y=r.y,
                                 area=int(r.area), track=r.track))
            n += 1
        print(f"{win_id} piece {k} ({vid} {t0:.0f}-{t1:.0f}s): "
              f"{tracked['track'].nunique()} tracks, {n} crops")

    pd.DataFrame(manifest).to_csv(crops_dir / "manifest.csv", index=False)
    print(f"\n{len(manifest)} crops written to {crops_dir}")


if __name__ == "__main__":
    main()
