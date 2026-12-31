"""Second opinion on the lyric timing: place every syllable on the sixteenth-note grid by search.

eSpeak NG, a rule-based formant synthesizer (no learned model), speaks each line and
says which phoneme starts when. That gives a template per syllable: a consonant
cluster, then a vowel. Dynamic programming picks the grid slot for each vowel so that
hiss, stops and vowel color best match the isolated vocal, with rests in between.

A singer lands vowels, not consonants, on the beat, so `hit` is the vowel onset.

    uv run --with espeakng-loader python timing/align.py [index ...]
"""
import ctypes as C
import json
import sys

import espeakng_loader
import numpy as np
from scipy import ndimage, signal
from scipy.fft import dct

from beats import ROOT, SR
from lyrics import SONG
from voice import cached

HOP = 480  # 10 ms
VOWEL = set("aeiouAEIOU03@V")


class Ev(C.Structure):
    class Id(C.Union):
        _fields_ = [("number", C.c_int), ("name", C.c_char_p), ("string", C.c_char * 8)]
    _fields_ = [("type", C.c_int), ("uid", C.c_uint), ("text_position", C.c_int), ("length", C.c_int),
                ("audio_position", C.c_int), ("sample", C.c_int), ("user_data", C.c_void_p), ("id", Id)]


def synth():
    lib = C.CDLL(espeakng_loader.get_library_path())
    lib.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
    lib.espeak_SetVoiceByName.argtypes = [C.c_char_p]
    lib.espeak_Synth.argtypes = [C.c_char_p, C.c_size_t, C.c_uint, C.c_int, C.c_uint, C.c_uint, C.c_void_p, C.c_void_p]
    rate = lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 1)
    if rate <= 0:
        raise RuntimeError("eSpeak NG found no voice data")
    chunks, events = [], []
    Callback = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.POINTER(Ev))

    @Callback
    def cb(wav, n, ev):
        if wav and n:
            chunks.append(np.ctypeslib.as_array(wav, (n,)).copy())
        k = 0
        while ev[k].type:
            if ev[k].type == 7:
                events.append((ev[k].audio_position / 10, ev[k].id.string.decode(errors="ignore")))
            k += 1
        return 0

    lib.espeak_SetSynthCallback.argtypes = [Callback]
    lib.espeak_SetSynthCallback(cb)
    lib.espeak_SetVoiceByName(b"en-us+f3")
    lib.espeak_SetParameter(1, 120, 0)
    lib.espeak_SetParameter(3, 85, 0)

    def say(text):
        chunks.clear(), events.clear()
        b = text.encode()
        lib.espeak_Synth(b, len(b) + 1, 0, 1, 0, 1, None, None)
        x = np.concatenate(chunks).astype(float) / 32768
        ev = [(t, p.lstrip("',%=_:|")) for t, p in events]
        return signal.resample_poly(x, SR, rate), [(t, p) for t, p in ev if p]
    say.keep = cb  # the DLL only holds a bare pointer to it
    return say


def feats(x):
    """Spectral envelope without pitch, plus hiss, brightness and loudness. One row per 10 ms."""
    n = 1200
    x = np.pad(x, (n // 2, n // 2))
    k = (len(x) - n) // HOP + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::HOP][:k] * np.hanning(n)
    p = np.abs(np.fft.rfft(fr, 2048)) ** 2
    f = np.fft.rfftfreq(2048, 1 / SR)
    mel = 2595 * np.log10(1 + f / 700)
    c = np.linspace(2595 * np.log10(1 + 180 / 700), 2595 * np.log10(1 + 10000 / 700), 30)
    fb = np.maximum(0, 1 - np.abs(mel[None] - c[1:-1, None]) / (c[1] - c[0]))
    e = np.log(p @ fb.T + 1e-7)
    e = np.maximum(e, e.max() - 9)
    band = lambda a, b: np.log(p[:, (f >= a) & (f < b)].sum(1) + 1e-6)
    low, mid, hi = band(250, 1100), band(1900, 3400), band(5000, 10000)
    cep = dct(e, axis=1, norm="ortho")[:, 1:8]
    return np.column_stack([0.8 * cep, 2.2 * (hi - low), 2.0 * (mid - low), 1.6 * e.mean(1)])


def norm(F, w=None):
    if w is None:
        return (F - F.mean(0)) / (F.std(0) + 1e-6)
    m = ndimage.uniform_filter1d(F, w, axis=0)
    s = np.sqrt(np.maximum(1e-6, ndimage.uniform_filter1d(F**2, w, axis=0) - m**2))
    return (F - m) / s


WEIGHT = np.array([0.8] * 7 + [2.2, 2.0, 1.6])
WEIGHT = WEIGHT / np.sqrt((WEIGHT**2).sum())


def dist(A, B):
    return np.sqrt((((A[:, None] - B[None]) * WEIGHT) ** 2).sum(2))


def syllables(say, text):
    x, ph = say(text)
    F = norm(feats(x))
    n = len(F)
    ph = [(t, p, ph[i + 1][0] if i + 1 < len(ph) else n) for i, (t, p) in enumerate(ph)]
    out, cluster = [], None
    for t, p, e in ph:
        if p[0] in VOWEL:
            a = int(cluster if cluster is not None else t)
            out.append((F[a:int(t)], F[int(t):max(int(t) + 3, int(e))]))
            cluster = None
        elif cluster is None:
            cluster = t
    tail = F[int(cluster):min(n, int(ph[-1][2]) + 1)] if cluster is not None else F[:0]
    return out, tail


GAR = 0.86


def place(obs, syl, tail, slots):
    """obs: frames in the window. slots: [(frame, penalty)]. Returns the chosen slot index per syllable."""
    T, _S = len(obs), len(syl)
    fr = np.array([s[0] for s in slots])
    pen = np.array([s[1] for s in slots])
    lead = np.arange(T + 1) * GAR
    A = None
    back = []

    def cluster_cost(C_):
        """cost and start frame of the consonants when the vowel lands on each slot"""
        if not len(C_):
            return [(np.zeros(len(fr)), fr)]
        cum = []
        for r in (0.6, 1.0, 1.5):
            L = max(2, int(round(len(C_) * r)))
            W = C_[np.minimum(len(C_) - 1, (np.arange(L) * len(C_) / L).astype(int))]
            s = fr - L
            ok = s >= 0
            c = np.full(len(fr), np.inf)
            idx = np.maximum(0, s)[:, None] + np.arange(L)[None]
            d = np.sqrt((((obs[np.minimum(idx, T - 1)] - W[None]) * WEIGHT) ** 2).sum(2)).sum(1)
            c[ok] = d[ok]
            cum.append((c, np.maximum(0, s)))
        return cum

    def vowel_run(V):
        """M[i, e]: best cost from vowel onset at slot i until frame e, vowel then rest"""
        D = dist(obs, V)
        N = len(V)
        M = np.full((len(fr), T + 1), np.inf)
        for i, t0 in enumerate(fr):
            c = np.full(N, np.inf)
            run = np.inf
            for t in range(t0, min(T, t0 + 260)):
                if t == t0:
                    c = np.where(np.arange(N) == 0, D[t], np.inf)
                else:
                    c = np.minimum(np.minimum(c + 0.02, np.concatenate([[np.inf], c[:-1]])),
                                   np.concatenate([[np.inf, np.inf], c[:-2]]) + 0.12) + D[t]
                run = min(run + GAR, c[max(0, N - 3):].min())
                if t - t0 >= 6:
                    M[i, t + 1] = run
        return M

    for k, (Cn, V) in enumerate(syl):
        cc = cluster_cost(Cn)
        cand = np.stack([(lead[s] if A is None else A[s]) + c for c, s in cc])
        pick = cand.argmin(0)
        best = cand[pick, np.arange(len(fr))] + pen
        starts = np.stack([s for _, s in cc])[pick, np.arange(len(fr))]
        M = vowel_run(V) + best[:, None]
        back.append((starts, M.argmin(0)))
        A = M.min(0)
    L = len(tail)
    if L:
        idx = np.arange(T - L + 1)[:, None] + np.arange(L)[None]
        d = np.sqrt((((obs[idx] - tail[None]) * WEIGHT) ** 2).sum(2)).sum(1)
        tot = A[: T - L + 1] + d + GAR * (T - L - np.arange(T - L + 1))
        e, end = int(tot.argmin()), int(tot.argmin()) + L
    else:
        tot = A + GAR * (T - np.arange(T + 1))
        e = end = int(tot.argmin())
    total, sel, vend = float(tot.min()), [], []
    for starts, who in reversed(back):
        i = int(who[e])
        sel.append(i)
        vend.append(e)
        e = int(starts[i])
    return sel[::-1], vend[::-1], end, total / T


def main():
    """Search each line again without being told the answer, then report where the two readings disagree."""
    g = json.loads((ROOT / "timing" / "beats.json").read_text())
    sec = lambda b: g["phase"] + b * g["beat"]
    say = synth()
    song = {w: norm(feats(cached(w)), 900) for w in (False, True)}
    pick = [int(a) for a in sys.argv[1:]] or range(len(SONG))
    out = []
    for i in pick:
        kind, n, text, words, stop = SONG[i]
        toks = [w for w, _ in words]
        read = [b for _, bs in words for b in bs]
        syl, tail = syllables(say, " ".join(toks))
        if len(syl) != len(read):  # eSpeak contracted something, so speak the words apart
            parts = [syllables(say, w) for w in toks]
            syl, tail = [s for p in parts for s in p[0]], parts[-1][1]
        if len(syl) != len(read):
            print(f"{i:2d} {text}: {len(syl)} spoken syllables, {len(read)} written")
            continue
        a, b = sec(read[0] - 1.6), min(sec(stop + 1.2), g["duration"] - 0.1)
        t0, t1 = int(a * 100), int(b * 100)
        slots = []
        for k in range(int((read[0] - 1.6) * 4), int((stop + 1.2) * 4) + 1):
            for off, p in ((0, 0), (-2, .35), (2, .35), (-4, 1.0), (4, 1.0)):
                q = int(round(sec(k / 4) * 100)) - t0 + off
                if 0 <= q < t1 - t0 - 4:
                    slots.append((q, p + (0 if k % 2 == 0 else 1.6), k))
        best = min(((*place(song[w][t0:t1], syl, tail, [(s[0], s[1]) for s in slots]), w) for w in (False, True)), key=lambda r: r[3])
        found = [slots[j][2] / 4 for j in best[0]]
        far = [(r, f) for r, f in zip(read, found) if abs(r - f) > 0.5]
        out.append(sum(abs(r - f) <= 0.5 for r, f in zip(read, found)) / len(read))
        print(f"{i:2d} {out[-1]:4.0%} {text:52s}" + "  ".join(f"{r:g}->{f:g}" for r, f in far))
    print(f"\nmean agreement within an eighth note: {np.mean(out):.0%}")


if __name__ == "__main__":
    main()
