"""Vocal isolation and spectrogram plates for timing lyrics by eye.

The lead vocal is center-panned and moves in pitch, so three classic masks find it:
  1. center mask      keep bins where left and right agree in level and phase
  2. long-window HPSS drop bins that hold still in time (pads, bass, chords)
  3. short-window HPSS drop bins that are flat across frequency (drums)

    uv run python timing/voice.py out.wav           # isolated vocal
    uv run python timing/voice.py plates DIR A B    # labeled spectrograms of A..B seconds
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, signal
from scipy.io import wavfile

from beats import ROOT, SR, load


def _stft(x, n, hop):
    return signal.stft(x, SR, nperseg=n, noverlap=n - hop, boundary="zeros", padded=True)[2]


def _istft(z, n, hop, length):
    return signal.istft(z, SR, nperseg=n, noverlap=n - hop, boundary=True)[1][:length]


def _soft(a, b, p=2.0):
    a, b = a**p, b**p
    return a / (a + b + 1e-12)


def isolate(x, wide=False):
    """wide=True skips the center mask, for choruses where the vocal is doubled left and right."""
    length = len(x)
    n, hop = 4096, 1024
    L, R = _stft(x[:, 0], n, hop), _stft(x[:, 1], n, hop)
    mid = 0.5 * (L + R)
    agree = 2 * np.real(L * np.conj(R)) / (np.abs(L) ** 2 + np.abs(R) ** 2 + 1e-12)
    center = 1.0 if wide else np.clip((agree - 0.55) / 0.4, 0, 1) ** 1.5
    v = _istft(mid * center, n, hop, length)

    n, hop = 8192, 2048
    z = _stft(v, n, hop)
    m = np.abs(z)
    still = ndimage.median_filter(m, (1, 23))
    moving = ndimage.median_filter(m, (15, 1))
    v = _istft(z * _soft(moving, still * 0.9), n, hop, length)

    n, hop = 1024, 256
    z = _stft(v, n, hop)
    m = np.abs(z)
    held = ndimage.median_filter(m, (1, 15))
    flat = ndimage.median_filter(m, (15, 1))
    v = _istft(z * _soft(held, flat * 0.7), n, hop, length)
    sos = signal.butter(4, [160, 11000], "bandpass", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, v)


def cached(wide=False):
    f = ROOT / "out" / "cache" / ("voice_wide.npy" if wide else "voice.npy")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, isolate(load(), wide).astype(np.float32))
    return np.load(f)


CM = np.array([[8, 8, 12], [38, 24, 60], [110, 40, 80], [200, 80, 50], [250, 170, 60], [255, 250, 215]], float)


def color(v):
    v = np.clip(v, 0, 1) * (len(CM) - 1)
    i = np.minimum(v.astype(int), len(CM) - 2)
    f = (v - i)[..., None]
    return (CM[i] * (1 - f) + CM[i + 1] * f).astype(np.uint8)


def plate(path, a, b, words=(), width=1560, voice=None, title=""):
    """Mel-spaced spectrogram of the isolated vocal, beat grid on top, word marks below."""
    g = json.loads((ROOT / "timing" / "beats.json").read_text())
    voice = cached() if voice is None else voice
    pad = 2048
    i0, i1 = int(a * SR), int(b * SR)
    seg = np.pad(voice[max(0, i0 - pad):i1 + pad], (max(0, pad - i0), 0))
    n = 1536
    hop = max(1, (i1 - i0) // width)
    frames = np.stack([seg[k:k + n] for k in range(pad - n // 2, pad - n // 2 + hop * width, hop) if k + n <= len(seg)])
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), 4096)).T
    f = np.fft.rfftfreq(4096, 1 / SR)
    h = 360
    mel = lambda q: 2595 * np.log10(1 + q / 700)
    want = 700 * (10 ** (np.linspace(mel(9500), mel(150), h) / 2595) - 1)
    rows = np.stack([np.interp(want, f, spec[:, k]) for k in range(spec.shape[1])], 1)
    db = 20 * np.log10(rows + 1e-6)
    top = np.percentile(db, 99.7)
    img = color((db - (top - 48)) / 48)
    rms = np.sqrt((frames**2).mean(1))
    W, H = img.shape[1], h + 150
    im = Image.new("RGB", (W, H), (14, 14, 18))
    im.paste(Image.fromarray(img), (0, 24))
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(15)
    x = lambda t: (t - a) / (b - a) * W
    k = int(np.ceil((a - g["phase"]) / (g["beat"] / 4)))
    while (t := g["phase"] + k * g["beat"] / 4) < b:
        if k % 4 == 0:
            d.line([(x(t), 24), (x(t), h + 24)], fill=(90, 200, 255) if k % 16 == 0 else (60, 110, 150))
        else:
            d.line([(x(t), h + 14), (x(t), h + 24)], fill=(80, 110, 130))
        k += 1
    for s in np.arange(np.ceil(a * 5) / 5, b, 0.2):
        big = abs(s - round(s)) < 1e-6
        d.line([(x(s), 16 if big else 19), (x(s), 24)], fill=(230, 230, 230))
        d.text((x(s) + 2, 2), f"{s:.1f}", fill=(255, 255, 255) if big else (130, 130, 140), font=font)
    e = (rms / (rms.max() + 1e-9) * 40)
    d.line([(q, h + 68 - e[q]) for q in range(len(e))], fill=(120, 230, 140))
    for j, (w, s, t) in enumerate(words):
        if t < a or s > b:
            continue
        c = (255, 210, 90) if j % 2 else (255, 130, 110)
        d.line([(x(s), 24), (x(s), h + 74)], fill=c)
        d.rectangle([x(s), h + 72, x(t), h + 76], fill=c)
        d.text((x(s) + 2, h + 80 + 20 * (j % 3)), w, fill=c, font=font)
    if title:
        d.text((8, 28), title, fill=(255, 255, 255), font=font)
    im.save(path)


def main():
    if sys.argv[1] == "plates":
        out, a, b = Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
        out.mkdir(parents=True, exist_ok=True)
        plate(out / f"v{a:06.2f}.png", a, b, voice=cached("wide" in sys.argv))
    else:
        v = cached()
        wavfile.write(sys.argv[1], SR, (v / np.abs(v).max() * 0.9).astype(np.float32))


if __name__ == "__main__":
    main()
