"""Copies for the web, cut from the 4K master so that each file fits Cloudflare's 25 MiB limit.

    im-upping-my-pdoom/        H.264 + AAC, 1080p      a playlist of six-second files (HLS), for Safari and Chrome
    im-upping-my-pdoom.webm    AV1 + Opus, 1080p       one file, for browsers without HLS
    im-upping-my-pdoom.jpg     the poster
    im-upping-my-pdoom.vtt     the lyrics as captions
    embed.html                 what to paste into the post
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

from film import FPS, PRE, TAIL
from lyrics import SONG, sec

LIMIT = 25 * 1024 * 1024
NAME = "im-upping-my-pdoom"
FOLDER = "/img/last-normal-christmas"  # where the post keeps its pictures
POSTER = 1.0                           # seconds into the film

EMBED = """<figure>
  <video controls playsinline preload="none" onclick="if (!this.readyState) this.play()" width="1920" height="1080" style="width: 100%; height: auto" poster="{folder}/{name}.jpg" aria-label="Music video for I'm Upping My P(doom). A wooden advent calendar opens one miniature scene per lyric while a sign on its front counts P(doom) from 5% up to 99.9%.">
    <source src="{folder}/{name}/index.m3u8" type="application/vnd.apple.mpegurl">
    <source src="{folder}/{name}.webm" type='video/webm; codecs="av01.0.08M.10, opus"'>
    <track kind="captions" src="{folder}/{name}.vtt" srclang="en" label="Lyrics">
  </video>
  <figcaption>Every frame of this is Claude Opus 5.6 writing code. The song is <a href="https://x.com/slimer48484/status/2097752569212756134">deckard's Claude-Pop version</a> of "I'm Upping My P(doom)", made with Suno. <a href="https://docs.osmarks.net/hypha/p(doom)_song_objectively_correct_interpretation">The words</a> are by osmarks and MusicPerson, with lines from the EleutherAI Discord and an older Claude.</figcaption>
</figure>
"""


def run(*a):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, a)], check=True)


def two_pass(src, out, codec, audio, kbps, scale):
    """Encode to a size: aim a little under the limit, and lower the aim if a try comes out over it."""
    seconds = PRE + TAIL
    rate = int((LIMIT * 0.965 * 8 / seconds) / 1000 - kbps)
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(4):
            log = Path(tmp) / "pass"
            head = ["-i", src, "-vf", f"scale=-2:{scale}:flags=lanczos,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709", "-pix_fmt", "yuv420p10le" if "av1" in codec[1] else "yuv420p", *codec, "-b:v", f"{rate}k", "-passlogfile", log]
            run(*head, "-pass", 1, "-an", "-f", "null", "-")
            run(*head, "-pass", 2, *audio, "-b:a", f"{kbps}k", "-movflags", "+faststart", "-metadata", "title=I'm Upping My P(doom)", out)
            if out.stat().st_size <= LIMIT:
                return
            rate = int(rate * LIMIT / out.stat().st_size * 0.985)
    raise RuntimeError(f"{out.name} will not fit under 25 MiB")


def stream(src, folder):
    """Cloudflare's static hosting ignores range requests, and without those Safari won't play a plain file. A playlist needs none."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    run("-i", src, "-vf", "scale=-2:1080:flags=lanczos,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryslow", "-profile:v", "high", "-level:v", "4.0", "-refs", 4, "-crf", 25, "-maxrate", "5M", "-bufsize", "10M",
        "-g", FPS * 6, "-force_key_frames", "expr:gte(t,n_forced*6)", "-c:a", "aac", "-b:a", "160k",
        "-f", "hls", "-hls_time", 6, "-hls_playlist_type", "vod", "-hls_flags", "independent_segments", "-hls_segment_type", "fmp4", "-hls_segment_filename", (folder / "%02d.m4s").as_posix(), (folder / "index.m3u8").as_posix())


def captions():
    stamp = lambda t: f"{int(t // 3600):02d}:{int(t // 60 % 60):02d}:{t % 60:06.3f}"
    rows = ["WEBVTT", ""]
    for i, (_, _, text, words, end) in enumerate(SONG):
        a = sec(words[0][1][0]) + PRE - 0.1
        z = sec(end) + PRE
        if i + 1 < len(SONG):
            z = min(z, sec(SONG[i + 1][3][0][1][0]) + PRE - 0.12)
        rows += [f"{stamp(a)} --> {stamp(z)}", text.replace("|", ""), ""]
    return "\n".join(rows)


def main(master, folder):
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / NAME
    (folder / f"{NAME}.vtt").write_text(captions(), encoding="utf-8")
    (folder / "embed.html").write_text(EMBED.format(name=NAME, folder=FOLDER), encoding="utf-8")
    run("-ss", POSTER, "-i", master, "-frames:v", 1, "-vf", "scale=1920:-2:flags=lanczos", "-q:v", 3, f.with_suffix(".jpg"))
    stream(master, f)
    two_pass(master, f.with_suffix(".webm"), ["-c:v", "libsvtav1", "-preset", 3, "-g", FPS * 5, "-svtav1-params", "tune=0:film-grain=6:film-grain-denoise=1"], ["-c:a", "libopus"], 112, 1080)
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            print(f"{p.relative_to(folder).as_posix():34s} {p.stat().st_size / 1048576:6.2f} MiB")
