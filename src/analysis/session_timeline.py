"""
Mean SAM3 fish count per minute across the whole of recording 0534
(2024-11-15), GP1 and GP4, with turtle / AUV / control / shark spans marked.

Time axis: minutes since the first frame of GX070534 (the first GP1 chapter
on disk).  GP1 chapters are joined using each chapter's real frame count
(read from the MP4 when present, else from the CSV; GX100534's CSV stops at
frame 20909 of 21270).  GP4 frames are placed on the GP1 clock with the
per-chapter lag in config/gp4_clock_lag.csv (t_GP1 = t_GP4 - lag).
A minute is plotted only if at least half of its frames have detections rows.

    python -m src.analysis.session_timeline
Writes figures/session/timeline_0534.{png,svg} and
species_work/timeline/{per_minute,per_chapter}.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT, ANNOTATED_VIDEO_DIR
from config.transects import (TURTLE_TRANSECTS, AUV_TRANSECTS,
                              CONTROL_SEGMENTS, SHARK_TRANSECTS)

FPS = 30000 / 1001
GP1_CHAPTERS = [f"GX{n:02d}0534" for n in range(7, 22)]
# Real frame counts (cv2 on the MP4s; GoPro chapters alternate 21300/21270
# and file size tracks it: ~4.005 GB = 21300, ~4.000 GB = 21270).
GP1_NFRAMES = {"GX070534": 21300, "GX080534": 21300, "GX090534": 21300,
               "GX100534": 21270, "GX110534": 21300, "GX120534": 21270,
               "GX130534": 21300, "GX140534": 21300, "GX150534": 21300,
               "GX160534": 21300, "GX170534": 21270, "GX180534": 21270,
               "GX190534": 21300, "GX200534": 21300, "GX210534": 21300}
OUT_FIG = PROJECT_ROOT / "figures" / "session"
OUT_TAB = PROJECT_ROOT / "species_work" / "timeline"

C_GP1, C_GP4 = "#257de0", "#f47230"
C_TURTLE, C_AUV, C_CTRL = "#00b894", "#f2a600", "#9c9c9c"


def chapter_offsets() -> dict[str, float]:
    off, t = {}, 0.0
    for v in GP1_CHAPTERS:
        off[v] = t
        t += GP1_NFRAMES[v] / FPS
    return off


def read_counts(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, usecols=["frame_ID", "fish_count"])
    df["frame"] = df["frame_ID"].str.extract(r"(\d+)")[0].astype(int)
    return df[["frame", "fish_count"]]


def load_camera(cam: str, off: dict, lags: dict) -> pd.DataFrame:
    parts = []
    for v1 in GP1_CHAPTERS:
        vid = v1 if cam == "GP1" else v1.replace("534", "407")
        csv = ANNOTATED_VIDEO_DIR / cam / vid / "fish_detections.csv"
        if not csv.exists():
            continue
        d = read_counts(csv)
        t_local = d["frame"] / FPS - (lags.get(v1, 0.0) if cam == "GP4" else 0.0)
        d["t_abs"] = off[v1] + t_local
        d["chapter"] = v1
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def per_minute(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(minute=np.floor(d["t_abs"] / 60).astype(int))
    g = d.groupby("minute")["fish_count"].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= 0.5 * 60 * FPS]
    return g


def spans(segs, off):
    out = []
    for s in segs:
        a = off[s["videos"][0]] + s["starts"][0]
        b = off[s["videos"][-1]] + s["ends"][-1]
        out.append((s["id"], a / 60, b / 60))
    return out


def main():
    off = chapter_offsets()
    lag = pd.read_csv(PROJECT_ROOT / "config" / "gp4_clock_lag.csv", comment="#")
    lags = dict(zip(lag["gp1_video"], lag["lag_s_gp4_minus_gp1"]))

    cams = {c: load_camera(c, off, lags) for c in ("GP1", "GP4")}
    pm = {c: per_minute(d) for c, d in cams.items()}

    OUT_TAB.mkdir(parents=True, exist_ok=True)
    pd.concat([p.assign(camera=c) for c, p in pm.items()]).to_csv(
        OUT_TAB / "per_minute.csv", index=False)
    chap = (pd.concat([d.assign(camera=c) for c, d in cams.items()])
            .groupby(["camera", "chapter"])["fish_count"]
            .agg(["mean", "size"]).reset_index())
    chap["start_min"] = chap["chapter"].map(off) / 60
    chap.to_csv(OUT_TAB / "per_chapter.csv", index=False)
    print(chap.to_string(index=False, float_format="%.1f"))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
    sp = {"turtle": spans(TURTLE_TRANSECTS, off), "AUV": spans(AUV_TRANSECTS, off),
          "control": spans(CONTROL_SEGMENTS, off), "shark": spans(SHARK_TRANSECTS, off)}
    for ax, cam, col in zip(axes, ("GP1", "GP4"), (C_GP1, C_GP4)):
        for (lab, c) in (("turtle", C_TURTLE), ("AUV", C_AUV)):
            for i, (_, a, b) in enumerate(sp[lab]):
                ax.axvspan(a, b, color=c, alpha=0.35, lw=0,
                           label=f"{lab} transect" if i == 0 else None)
        for i, (_, a, b) in enumerate(sp["control"]):
            ax.axvspan(a, b, ymin=0, ymax=0.04, color=C_CTRL, lw=0,
                       label="control clip" if i == 0 else None)
        for _, a, b in sp["shark"]:
            ax.axvline(a, color="#333333", lw=0.8, ls=":", label="shark (GX160534 607 s)")
        p = pm[cam]
        # break the line where minutes are missing
        m = p["minute"].to_numpy()
        y = p["mean"].to_numpy().astype(float)
        full = np.arange(m.min(), m.max() + 1)
        yy = pd.Series(y, index=m).reindex(full).to_numpy()
        ax.plot(full + 0.5, yy, color=col, lw=2, label=f"{cam} mean count / min")
        for v in GP1_CHAPTERS:
            ax.axvline(off[v] / 60, color="#dddddd", lw=0.6, zorder=0)
        ax.set_ylabel(f"{cam} fish / frame")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
    for v in GP1_CHAPTERS:
        axes[0].text(off[v] / 60 + 0.3, axes[0].get_ylim()[1] * 0.97,
                     v[2:4], fontsize=7, color="#777777", va="top")
    axes[1].set_xlabel("minutes since start of GX070534 (chapter numbers along the top)")
    fig.suptitle("Recording 0534 (2024-11-15): mean SAM3 fish count per minute", x=0.01,
                 ha="left", fontsize=10)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    keep = {l: h for h, l in zip(h0 + h1, l0 + l1)}
    fig.legend(keep.values(), keep.keys(), loc="lower center", ncol=6,
               fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT_FIG / f"timeline_0534.{ext}", dpi=160)
    print(f"wrote {OUT_FIG}/timeline_0534.png")


if __name__ == "__main__":
    main()
