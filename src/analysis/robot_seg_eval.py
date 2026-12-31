"""
Score the GP1 robot segmentation pilot against the hand-marked frames.

Plan: src/analysis/SESSION_FID_PLAN.md, section 2.

Inputs
    species_work/robot_seg/<video>_<t0>_<t1>.csv   (src.analysis.robot_seg_pilot)
    species_work/robot_seg/ground_truth_1fps.csv   (marked by eye at 1 fps;
        states visible / absent / uncertain; uncertain seconds are left out)

For each prompt, and each union of two prompts, and each score cutoff on a
0.05 grid, a frame counts as detected when the prompt's best mask scores at
or above the cutoff.  At the marked seconds:
    detection rate      = detected / visible
    false-positive rate = detected / absent
Each prompt's operating cutoff is the lowest cutoff whose false-positive rate
is <= 0.05.  At that cutoff, entry and exit of each visible span are the
first and last frames of a run of >= 1 s of consecutive detection (all
frames, not only the marked seconds) that overlaps the span; they are
compared with the first and last marked visible second.

Go criterion (all three, for one prompt or a union of two):
    detection rate >= 0.85, false-positive rate <= 0.05, and entry and exit
    both within 1 s of the marks in at least 5 of the 6 pilot passes.
    On GP1 the AUV stays in view between A2 and A3, so the six passes form
    five visible spans (T1, T2, T4, A1, A2-A3); the criterion is applied as
    "all but one span".  T3, partly inside the T2 buffer, is not scored.

    python -m src.analysis.robot_seg_eval
Writes results/robot_seg_pilot/{rates,operating_points,spans}.csv.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT
from src.analysis.robot_seg_pilot import PROMPTS, FPS

SEG = PROJECT_ROOT / "species_work" / "robot_seg"
OUT = PROJECT_ROOT / "results" / "robot_seg_pilot"
CUTS = np.round(np.arange(0.05, 0.96, 0.05), 2)
MAX_FP, MIN_DET, TOL_S, RUN_S = 0.05, 0.85, 1.0, 1.0


def load_scores() -> pd.DataFrame:
    """Best score per video, frame and prompt (0 when nothing was found)."""
    parts = []
    for p in sorted(SEG.glob("GX*_*_*.csv")):
        d = pd.read_csv(p)
        d = d[d["rank"] <= 1]
        parts.append(d[["video", "frame", "t", "prompt", "score"]])
    d = pd.concat(parts).fillna({"score": 0.0})
    w = d.pivot_table(index=["video", "frame"], columns="prompt", values="score",
                      aggfunc="max").fillna(0.0).reset_index()
    return w


def load_truth() -> pd.DataFrame:
    g = pd.read_csv(SEG / "ground_truth_1fps.csv")
    rows = [dict(video=r.video, second=s, state=r.state, note=r.note)
            for r in g.itertuples() for s in range(int(r.start_s), int(r.end_s) + 1)]
    return pd.DataFrame(rows)


def spans(g: pd.DataFrame) -> list[dict]:
    """Visible spans, with the pass label from the note."""
    out = []
    for r in g[g.state == "visible"].itertuples():
        label = str(r.note).split(":")[0] if isinstance(r.note, str) else ""
        if "T3" in label:      # not a pilot pass; cut by the processed window
            continue
        out.append(dict(video=r.video, first_s=r.start_s, last_s=r.end_s, label=label))
    return out


def runs(mask: np.ndarray, frames: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """(first frame, last frame) of runs of consecutive detected frames."""
    out, start, prev = [], None, None
    for f, m in zip(frames, mask):
        if m and start is not None and f == prev + 1:
            prev = f
            continue
        if start is not None and prev - start + 1 >= min_len:
            out.append((start, prev))
        start, prev = (f, f) if m else (None, None)
    if start is not None and prev - start + 1 >= min_len:
        out.append((start, prev))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = load_scores()
    truth = load_truth()
    g = pd.read_csv(SEG / "ground_truth_1fps.csv")
    sp = spans(g)
    covered = {v: (w[w.video == v].frame.min(), w[w.video == v].frame.max()) for v in w.video.unique()}

    # score at the marked seconds (nearest frame)
    truth["frame"] = np.round(truth.second * FPS).astype(int)
    m = truth.merge(w, on=["video", "frame"], how="inner")
    m = m[m.state != "uncertain"]

    detectors = {p: [p] for p in PROMPTS}
    detectors.update({f"{a} + {b}": [a, b] for a, b in itertools.combinations(PROMPTS, 2)})

    rates = []
    for name, ps in detectors.items():
        s_sec = m[ps].max(axis=1).to_numpy()
        vis = (m.state == "visible").to_numpy()
        for c in CUTS:
            det = s_sec >= c
            rates.append(dict(detector=name, cutoff=c,
                              n_visible=int(vis.sum()), n_absent=int((~vis).sum()),
                              detection_rate=det[vis].mean(), fp_rate=det[~vis].mean()))
    rates = pd.DataFrame(rates)

    ops, span_rows = [], []
    for name, ps in detectors.items():
        r = rates[(rates.detector == name) & (rates.fp_rate <= MAX_FP)]
        if r.empty:
            ops.append(dict(detector=name, cutoff=np.nan, detection_rate=np.nan, fp_rate=np.nan,
                            spans_within_1s=0, n_spans=0, go=False))
            continue
        best = r.sort_values("cutoff").iloc[0]
        c = best.cutoff
        n_ok, n_sp = 0, 0
        for s in sp:
            lo, hi = covered.get(s["video"], (None, None))
            if lo is None:
                continue
            ww = w[w.video == s["video"]].sort_values("frame")
            det = ww[ps].max(axis=1).to_numpy() >= c
            rr = runs(det, ww.frame.to_numpy(), int(RUN_S * FPS))
            f0, f1 = s["first_s"] * FPS, (s["last_s"] + 1) * FPS
            hit = [(a, b) for a, b in rr if b >= f0 - TOL_S * FPS and a <= f1 + TOL_S * FPS]
            # spans cut by the processed window can only be scored at the open end
            cut_lo = s["first_s"] * FPS - lo < 2 * FPS
            cut_hi = hi - f1 < 2 * FPS
            if hit:
                entry, exit_ = hit[0][0] / FPS, (hit[-1][1] + 1) / FPS
                d_in = entry - s["first_s"]
                d_out = exit_ - (s["last_s"] + 1)
            else:
                entry = exit_ = d_in = d_out = np.nan
            ok = (np.isfinite(d_in) and (cut_lo or abs(d_in) <= TOL_S)
                  and (cut_hi or abs(d_out) <= TOL_S))
            n_sp += 1
            n_ok += bool(ok)
            span_rows.append(dict(detector=name, cutoff=c, video=s["video"], label=s["label"],
                                  marked_first_s=s["first_s"], marked_last_s=s["last_s"] + 1,
                                  seg_entry_s=entry, seg_exit_s=exit_, entry_err_s=d_in,
                                  exit_err_s=d_out, n_runs=len(hit), within_1s=bool(ok)))
        ops.append(dict(detector=name, cutoff=c, detection_rate=best.detection_rate,
                        fp_rate=best.fp_rate, spans_within_1s=n_ok, n_spans=n_sp,
                        go=bool(best.detection_rate >= MIN_DET and n_ok >= n_sp - 1)))
    ops = pd.DataFrame(ops).sort_values(["go", "detection_rate"], ascending=False)
    rates.to_csv(OUT / "rates.csv", index=False)
    ops.to_csv(OUT / "operating_points.csv", index=False)
    pd.DataFrame(span_rows).to_csv(OUT / "spans.csv", index=False)
    pd.set_option("display.width", 200)
    print(ops.head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
