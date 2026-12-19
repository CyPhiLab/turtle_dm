"""
Clock lag between two cameras (GoPro 4 time minus GoPro 1 time) from audio.

Takes a window of GP1 audio starting at t0 and finds where it best matches in
the GP4 file (searching +/- `search` seconds), using normalised
cross-correlation of the band-passed waveform and of the 10 ms log envelope.
A clear peak has a high ratio to the second-best peak; check two windows.

Needs ffmpeg on PATH (module load FFmpeg).  Results: config/gp4_clock_lag.csv.

Usage:
    python src/species/audio_lag.py GP1.MP4 GP4.MP4 t0 [win=60] [search=120]
"""
import sys, subprocess, numpy as np
from scipy.signal import fftconvolve, butter, sosfiltfilt
SR = 16000
def load(f, start, dur):
    start = max(0.0, start)
    raw = subprocess.run(["ffmpeg","-v","error","-ss",str(start),"-t",str(dur),"-i",f,"-vn","-ac","1","-ar",str(SR),"-f","s16le","-"],capture_output=True,check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float64), start
def ncc(a, b):  # slide short a inside long b; returns normalized corr per offset
    a = (a - a.mean()) / (a.std() + 1e-12)
    c = fftconvolve(b, a[::-1], mode="valid")
    n = len(a); cs = np.concatenate([[0], np.cumsum(b)]); cs2 = np.concatenate([[0], np.cumsum(b*b)])
    mu = (cs[n:] - cs[:-n]) / n; sd = np.sqrt(np.maximum((cs2[n:] - cs2[:-n]) / n - mu**2, 1e-12))
    return c / (n * sd)
def report(name, r, rate, a_start, b_start):
    k = int(np.argmax(r)); lag = b_start + k / rate - a_start
    excl = max(1, int(rate * 0.5)); r2 = r.copy(); r2[max(0, k-excl):k+excl] = -np.inf
    print(f"  {name:9s} lag={lag:+.3f}s  peak={r[k]:.3f}  2nd={np.max(r2):.3f}  ratio={r[k]/max(np.max(r2),1e-9):.2f}")
gp1, gp4, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3])
win = float(sys.argv[4]) if len(sys.argv) > 4 else 60; search = float(sys.argv[5]) if len(sys.argv) > 5 else 120
a, a0 = load(gp1, t0, win); b, b0 = load(gp4, t0 - search, win + 2*search)
sos = butter(4, [200, 6000], btype="band", fs=SR, output="sos")
af, bf = sosfiltfilt(sos, a), sosfiltfilt(sos, b)
print(f"{gp1.split('/')[-1]} vs {gp4.split('/')[-1]}  GP1 window {a0:.0f}-{a0+win:.0f}s, GP4 searched {b0:.0f}-{b0+len(b)/SR:.0f}s")
report("waveform", ncc(af, bf), SR, a0, b0)
hop = SR // 100  # 10 ms envelope
env = lambda x: np.log(np.sqrt(np.add.reduceat(x**2, np.arange(0, len(x) - hop, hop)) / hop) + 1e-6)
report("envelope", ncc(env(af), env(bf)), 100, a0, b0)
