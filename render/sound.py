"""The soundtrack: the song, untouched, with a synthesized hearth before and after it."""

import numpy as np
from scipy import signal
from scipy.io import wavfile

from beats import ROOT, SR, load
from film import PRE, TAIL

SONG = ROOT / "audio" / "song.m4a"  # not in the repository: see README.md


def hearth(seconds, seed=5):
    """Fire: a breathing low rumble, a papery hiss, and hundreds of little snaps."""
    g = np.random.default_rng(seed)
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    band = lambda x, lo, hi, k=2: signal.sosfilt(signal.butter(k, [lo, hi], "bandpass", fs=SR, output="sos"), x)
    slow = np.interp(np.arange(n), np.linspace(0, n, int(seconds * 5) + 2), g.uniform(.5, 1, int(seconds * 5) + 2))
    for c in range(2):
        out[:, c] += 0.050 * band(g.normal(size=n), 45, 170) * slow + 0.0045 * band(g.normal(size=n), 900, 6500) * slow
    t = 0.0
    while t < seconds - 0.1:
        t += g.exponential(1 / 13)
        big = g.random() < 0.10
        L = int(SR * (g.uniform(.012, .045) if big else g.uniform(.002, .012)))
        f0 = g.uniform(700, 2600) if big else g.uniform(1800, 7500)
        x = band(g.normal(size=L + 256), f0 * .6, min(f0 * 1.7, 15000), 1)[256:] * np.exp(-np.arange(L) / (L * .22))
        x *= (g.uniform(.10, .26) if big else g.uniform(.015, .09)) / (np.abs(x).max() + 1e-9)
        i = int(t * SR)
        p = g.uniform(.2, .8)
        k = min(L, n - i)
        if k > 0:
            out[i:i + k] += x[:k, None] * (np.sqrt(1 - p), np.sqrt(p))
    # a small wooden room
    ir = np.zeros(int(.16 * SR))
    ir[0] = 1
    for d, a in ((.007, .30), (.013, .22), (.019, .17), (.031, .11), (.047, .07), (.071, .04)):
        ir[int(d * SR)] = a
    return np.stack([signal.fftconvolve(out[:, c], ir)[:n] for c in range(2)], 1)


def mix_file():
    f = ROOT / "out" / "cache" / ("soundtrack.wav" if SONG.exists() else "fireplace.wav")
    if not f.exists():
        if not SONG.exists():
            print("audio/song.m4a is missing, so the film gets its fireplace and no music. README.md says where the song is.", flush=True)
        song = load(SONG) if SONG.exists() else np.zeros((0, 2))
        n = int((PRE + TAIL) * SR)
        out = np.zeros((n, 2))
        i = int(PRE * SR)
        out[i:i + len(song)] += song[: n - i]
        t = np.arange(n) / SR - PRE
        env = np.interp(t, [-PRE, -PRE + .35, -.1, 1.1, 152.6, 156.4, TAIL - 1.3, TAIL], [0, 1, 1, 0, 0, 1, 1, 0])
        out += hearth(PRE + TAIL) * env[:, None] * 1.9
        f.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(f, SR, np.clip(out, -1, 1).astype(np.float32))
    return f
