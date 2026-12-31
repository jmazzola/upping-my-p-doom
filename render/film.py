"""The film: which shot is on when, and how to look at it.

    uv run python render/film.py sheet d01 d02 ...      contact sheet of each shot   out/stills/<shot>.png
    uv run python render/film.py still d01 --at 6.5     one frame (beat 6.5)         out/stills/<shot>_6.5.png
    uv run python render/film.py preview 0 60           quick draft with sound       out/preview.mp4   (beats, or "all")
    uv run python render/film.py render                 the real thing, in 4K        out/im-upping-my-pdoom-4k.mp4
    uv run python render/film.py web                    small copies of the above    out/web/

render works in short segments and keeps them. Run it again after a stop and it picks up where it left off; run it again after
editing a door and only that door is redone.

Options: --size 1920x1080  --spp 96  --n 8 (frames per sheet)
"""
import argparse
import hashlib
import importlib
import math
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "timing"), str(ROOT)]

import numpy as np
from PIL import Image, ImageDraw

from engine import Engine, camera  # noqa: F401  (shots use camera)
from lyrics import BEAT, SONG, beat, sec, words  # noqa: F401  (re-exported for shots)
from stage import FPS, LOOK, Stage, pil_font

OUT = ROOT / "out"
PRE, TAIL = 3.0, 168.9  # the film opens 3 s before the song and holds until this second of it


class Shot:
    """One door. Subclasses set `span` (first and last beat on screen), then build() the set and pose it in frame()."""
    span = (0.0, 4.0)
    look = {}
    slices = 1      # sets of poses inside one shutter opening; raise it when things move fast
    bounces = 5
    extra = 1.0     # sample multiplier for difficult light

    def build(self, s):
        raise NotImplementedError

    def frame(self, s, b):
        """Pose everything for beat b and return camera(...)."""
        raise NotImplementedError

    def slices_at(self, b):
        return self.slices

    def shutter_at(self, b):
        """How long the shutter stays open, 1 = half a frame. Longer smooths a fast zoom over a busy picture."""
        return 1.0

    def grade(self, b):
        """Per-frame overrides for the look, such as fades."""
        return {}


SHUTTER = 0.5 / FPS / 2 / BEAT  # half the shutter opening, in beats (180 degrees)


class Projector:
    def __init__(self):
        self.engine, self.shot, self.stage = Engine(), None, None

    def set(self, shot):
        if self.shot is shot:
            return
        self.shot, self.stage = shot, Stage()
        shot.build(self.stage)
        s = self.stage
        self.engine.load(s.meshes, np.array(s.mats), np.array(s.atlas.img))

    def steps(self, p, q, cam):
        """How many poses one exposure needs, so that a falling letter smears instead of stacking up."""
        both, i, j = np.intersect1d(p["who"][:, 0], q["who"][:, 0], return_indices=True)
        if not len(both):
            return 1
        ball = np.array([self.engine.ball[m] for m in p["who"][i, 1]])
        a, z = p["inst"]["r"][i].astype(float), q["inst"]["r"][j].astype(float)
        c, half = ball[:, :3, None], ball[:, 3:]
        mid = lambda r: (r[:, :, :3] @ c)[:, :, 0] + r[:, :, 3]
        pa, move = mid(a), 0.0
        spin = np.linalg.norm((z[:, :, :3] - a[:, :, :3]) * half[:, None, :], axis=1).max(1)
        move = np.maximum(np.linalg.norm(mid(z) - pa, axis=1), spin)
        v, d = pa - cam["o"][:3], cam["z"][:3].astype(float)
        depth = np.abs(v @ d)
        size = np.linalg.norm(half, axis=1) * np.linalg.norm(a[:, :, :3], axis=1).max(1)
        off = np.linalg.norm(v - np.outer(v @ d, d), axis=1) - size
        seen = (off < 1.1 * depth) & (depth > 1e-3)
        if not seen.any():
            return 1
        far = (move[seen] / depth[seen]).max() * 0.5 / float(cam["x"][3])  # as a share of the frame's height
        return int(min(20, math.ceil(far / 0.005)))

    def frame(self, shot, b, w, h, spp, index=0, blur=True):
        self.set(shot)
        s, e = self.stage, self.engine
        n, k = shot.slices_at(b) if blur else 1, SHUTTER * shot.shutter_at(b) if blur else 0.0
        ca = shot.frame(s, b - k)
        first = s.snapshot(e)
        cb = shot.frame(s, b + k)
        if blur:
            n = max(n, self.steps(first, s.snapshot(e), ca))
        poses = []
        for i in range(n):
            shot.frame(s, b - k + 2 * k * (i + 0.5) / n)
            poses.append({**s.snapshot(e), "ca": ca, "cb": cb})
        spp = max(4, int(round(spp * shot.extra / (2 * n))) * 2 * n)
        e.expose(w, h, poses, spp, index * 7919 + 13, shot.bounces)
        return e.develop({**LOOK, **shot.look, **shot.grade(b)}, index)


# ---------------------------------------------------------------- the edit

def shots():
    """Every shot, in order. A shot module exposes SHOTS = [Shot, ...]."""
    out = []
    for f in sorted((ROOT / "doors").glob("*.py")):
        if f.stem.startswith("_"):
            continue
        out += importlib.import_module(f"doors.{f.stem}").SHOTS
    return sorted(out, key=lambda x: x.span[0])


def pick(names):
    every = shots()
    by = {x.name: x for x in every}
    miss = [n for n in names if n not in by]
    if miss:
        sys.exit(f"no such shot: {', '.join(miss)}\nknown: {' '.join(by)}")
    return [by[n] for n in names] if names else every


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((img >> 8).astype(np.uint8)).save(path)


def sheet(p, shot, w, h, spp, n, cols=2):
    a, b = shot.span
    at = [a + (b - a) * (i + 0.5) / n for i in range(n)]
    rows = math.ceil(n / cols)
    im = Image.new("RGB", (w * cols, h * rows))
    d = ImageDraw.Draw(im)
    for i, t in enumerate(at):
        x, y = (i % cols) * w, (i // cols) * h
        im.paste(Image.fromarray((p.frame(shot, t, w, h, spp, abs(int(sec(t) * FPS))) >> 8).astype(np.uint8)), (x, y))
        d.text((x + 6, y + 4), f"{shot.name}  beat {t:.2f}", font=pil_font(max(11, h // 34)), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def encoder(path, w, h, crf, start=None, dur=None, preset="slow", extra=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
    if start is not None:
        from sound import mix_file
        cmd += ["-ss", f"{start + PRE:.4f}", "-t", f"{dur:.4f}", "-i", str(mix_file()), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "256k"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-movflags", "+faststart", *extra, str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def frames(every, t0, t1):
    """(frame number, beat, shot) for each frame between two song times."""
    for i in range(int(math.ceil((t0 + PRE) * FPS - 1e-6)), int(math.floor((t1 + PRE) * FPS + 1e-6))):
        b = beat((i + 0.5) / FPS - PRE)
        on = [x for x in every if x.span[0] <= b < x.span[1]]
        yield i, b, (on[-1] if on else None)


# ---------------------------------------------------------------- the master

CHUNK = 96  # frames per segment


def fingerprint(shot):
    """Changes whenever anything that draws this shot changes."""
    h, todo, seen = hashlib.sha1(), [], set()
    todo = sorted([*HERE.glob("*.py"), *HERE.glob("*.slang"), *(ROOT / "timing").glob("*.py")])
    todo = [f for f in todo if f.name not in ("film.py", "sound.py", "web.py", "voice.py", "align.py")]
    if shot:
        todo.append(Path(sys.modules[type(shot).__module__].__file__))
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        text = f.read_bytes()
        h.update(text)
        todo += [ROOT / "doors" / f"{m}.py" for m in re.findall(r"from doors\.(\w+) import", text.decode("utf-8"))]
    return h.hexdigest()[:10]


def master(every, w, h, spp, out):
    """Render every frame in segments, then join them under the soundtrack."""
    from sound import mix_file
    seg = OUT / "segments"
    seg.mkdir(parents=True, exist_ok=True)
    runs = []
    for i, b, x in frames(every, -PRE, TAIL):
        if not runs or runs[-1][0] is not x or len(runs[-1][1]) == CHUNK:
            runs.append((x, []))
        runs[-1][1].append((i, b))
    prints = {x: fingerprint(x) for x, _ in runs}
    files = [seg / f"{r[0][0]:05d}_{len(r)}_{h}p{spp}_{prints[x]}.mp4" for x, r in runs]
    left = sum(len(r) for (_, r), f in zip(runs, files) if not f.exists())
    total, done, t, p, black = left, 0, time.time(), Projector(), np.zeros((h, w, 3), np.uint16)
    print(f"{left} frames to render at {w}x{h}, {spp} samples", flush=True)
    for (x, r), f in zip(runs, files):
        if f.exists():
            continue
        tmp = f.with_suffix(".part")
        enc = encoder(tmp, w, h, 18, preset="medium", extra=("-x264-params", "keyint=48:open-gop=0", "-f", "mp4"))
        for i, b in r:
            enc.stdin.write((p.frame(x, b, w, h, spp, i) if x else black).tobytes())
        enc.stdin.close()
        if enc.wait():
            sys.exit(f"ffmpeg failed on {f.name}")
        tmp.replace(f)
        done += len(r)
        rate = (time.time() - t) / done
        print(f"{x.name if x else '-':6s} {done}/{total}  {rate:.2f} s/frame  {rate * (total - done) / 60:.0f} min left", flush=True)
    listing = seg / "list.txt"
    listing.write_text("".join(f"file '{f.name}'\n" for f in files))
    n = sum(len(r) for _, r in runs)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(mix_file()), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1", "-c:a", "aac", "-b:a", "320k", "-t", f"{n / FPS:.4f}", "-movflags", "+faststart", "-metadata", "title=I'm Upping My P(doom)", str(out)], check=True)
    for f in seg.glob("*.mp4"):  # drop what an older version of a door left behind
        if f not in files:
            f.unlink()
    print(f"{out}  {n} frames, {out.stat().st_size / 1e6:.0f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sheet", "still", "preview", "render", "web", "list"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--at", type=float)
    ap.add_argument("--size")
    ap.add_argument("--spp", type=int)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    size = lambda d: tuple(int(x) for x in (a.size or d).split("x"))
    if a.what == "list":
        for x in shots():
            print(f"{x.name:6s} beats {x.span[0]:7.2f} to {x.span[1]:7.2f}   {sec(x.span[0]):7.2f}s   {x.__doc__ or ''}")
        return
    t = time.time()
    if a.what == "sheet":
        w, h = size("640x360")
        todo = pick(a.args)
        p = Projector()
        for x in todo:
            t = time.time()
            f = OUT / "stills" / f"{x.name}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            sheet(p, x, w, h, a.spp or 48, a.n).save(f)
            print(f"{f.relative_to(ROOT)}  {time.time() - t:.1f}s")
    elif a.what == "still":
        w, h = size("1280x720")
        x = pick(a.args[:1])[0]
        b = a.at if a.at is not None else sum(x.span) / 2
        f = Path(a.out) if a.out else OUT / "stills" / f"{x.name}_{b:g}.png"
        save(Projector().frame(x, b, w, h, a.spp or 128, abs(int(sec(b) * FPS))), f)
        print(f"{f}  {time.time() - t:.1f}s")
    elif a.what == "render":
        w, h = size("3840x2160")
        master(shots(), w, h, a.spp or 64, Path(a.out) if a.out else OUT / "im-upping-my-pdoom-4k.mp4")
    elif a.what == "web":
        import web
        web.main(OUT / "im-upping-my-pdoom-4k.mp4", OUT / "web")
    else:
        every = shots()
        whole = not a.args or a.args[0] == "all"
        t0, t1 = (-PRE, TAIL) if whole else (max(-PRE, sec(float(a.args[0]))), sec(float(a.args[1])))
        w, h = size("640x360")
        f = Path(a.out) if a.out else OUT / "preview.mp4"
        i0 = int(math.ceil((t0 + PRE) * FPS - 1e-6)) / FPS - PRE
        enc = encoder(f, w, h, 20, i0, t1 - i0, "veryfast")
        p, n, black = Projector(), 0, np.zeros((h, w, 3), np.uint16)
        for i, b, x in frames(every, t0, t1):
            enc.stdin.write((p.frame(x, b, w, h, a.spp or 16, i) if x else black).tobytes())
            n += 1
            if n % 240 == 0:
                print(f"{x.name if x else '-':6s} {n} frames, {n / (time.time() - t):.2f} fps", flush=True)
        enc.stdin.close()
        enc.wait()
        print(f"{f}  {n} frames in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
