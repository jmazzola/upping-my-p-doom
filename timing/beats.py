"""Tempo, beat grid, sections and loudness envelopes, measured from the audio.

Plain signal processing: spectral flux for onsets, then a least-squares comb fit
for the grid. No learned models.

    uv run python timing/beats.py            # writes timing/beats.json
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parent.parent
SR = 48000


def load(path=ROOT / "audio" / "song.m4a"):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)


def band_flux(x, lo, hi, hop=240, n=2048):
    """Half-wave rectified log-spectral flux in one band, one value per 5 ms."""
    f, t, z = signal.stft(x, SR, nperseg=n, noverlap=n - hop, boundary="zeros", padded=True)
    m = np.log1p(200 * np.abs(z[(f >= lo) & (f < hi)]))
    d = np.maximum(0, m[:, 1:] - m[:, :-1]).mean(0)
    d = np.concatenate([[0], d])
    d -= ndimage.uniform_filter1d(d, 81)
    return np.maximum(0, d), t


def fit_grid(on, t, lo=125.0, hi=140.0):
    """Tempo and phase of the eighth-note comb that collects the most onset energy.

    Eighths are steadier than quarters here: the kick plays on every beat and the
    bass answers between them, so a quarter-note fit gets pulled off the grid.
    """
    def score(bpm):
        E = 30 / bpm
        s = (on * np.exp(-2j * np.pi * t / E)).sum()
        return abs(s), bpm, (-np.angle(s) / (2 * np.pi)) * E % E
    best = max(score(b) for b in np.arange(lo, hi, 0.02))
    return max(score(b) for b in np.arange(best[1] - 0.03, best[1] + 0.03, 0.001))


def main():
    x = load()
    mono = x.mean(1)
    dur = len(mono) / SR
    low, t = band_flux(mono, 30, 130)
    snr, _ = band_flux(mono, 1500, 6000)
    hat, _ = band_flux(mono, 7000, 16000)
    allb = low / low.max() + 0.6 * snr / snr.max() + 0.4 * hat / hat.max()
    _, bpm, phase = fit_grid(allb, t)
    bpm = round(bpm)  # the fit lands within 0.03 of a whole number and never drifts
    T = 60 / bpm
    env = np.sqrt(ndimage.uniform_filter1d(mono**2, 960))[::480]

    def jump(p, step):
        """Mean loudness rise across the grid lines p, p+step, ..."""
        k = np.arange(p, dur - 1, step)
        i = (k * 100).astype(int)
        return np.mean([env[a + 2:a + 22].mean() - env[max(0, a - 22):max(1, a - 2)].mean() for a in i])

    phase = max((phase, phase + T / 2), key=lambda p: jump(p, T))
    phase = max((phase + k * T for k in range(4)), key=lambda p: jump(p, 4 * T)) % (4 * T)
    n = int((dur - phase) / T) + 1
    beats = phase + T * np.arange(n)

    def at(env, times, w=0.035):
        k = int(w / (t[1] - t[0]))
        i = np.round(times / (t[1] - t[0])).astype(int)
        return np.array([env[max(0, a - k):a + k + 1].max(initial=0) for a in i])

    kb, sb = at(low, beats), at(snr, beats)
    print(f"duration {dur:.3f}s  bpm {bpm:.4f}  beat {T:.5f}s  first downbeat {phase:.4f}s")
    for p in range(4):
        print(f"  beat%4=={p}: kick {kb[p::4].mean():.4f}  snare {sb[p::4].mean():.4f}")

    rms = np.sqrt(ndimage.uniform_filter1d(mono**2, int(0.4 * SR)))[:: SR // 20]
    db = 20 * np.log10(rms + 1e-6)
    print("\nloudness by bar (dB), 4 beats each from the grid phase:")
    bars = phase + 4 * T * np.arange(int(dur / (4 * T)) + 1)
    row = []
    for i, b in enumerate(bars):
        a, c = int(b * 20), int(min(dur, b + 4 * T) * 20)
        lowe = at(low, b + T * np.arange(4)).mean()
        row.append(f"{i:3d} {b:7.2f}s {db[a:c].mean() if c > a else -99:6.1f} k{lowe / low.max():.2f}")
    for i in range(0, len(row), 4):
        print("  |  ".join(row[i:i + 4]))
    (ROOT / "timing" / "beats.json").write_text(json.dumps(
        {"duration": round(dur, 4), "bpm": round(bpm, 4), "beat": T, "phase": phase}, indent=1))


if __name__ == "__main__":
    main()
