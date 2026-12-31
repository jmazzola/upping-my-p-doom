# I'm Upping My P(doom), the advent calendar

**[Watch it on YouTube](https://www.youtube.com/watch?v=WZNArxeu7Bo)** (2:52)

[![Twelve of the doors](docs/doors.jpg)](https://www.youtube.com/watch?v=WZNArxeu7Bo)

A music video for "I'm Upping My P(doom)". There's a wooden advent calendar, and behind each door is one line of the song
as a little handmade scene. The sign on the front counts P(doom) from 5% up to 99.9%.

Every pixel is code: the 15,000 lines in this repository. There's no three.js, no Blender and no game engine. No image,
video or 3D generator made any of it, and no models or textures were downloaded. Claude Opus 5.6 wrote the toys, the light,
the camera, and even the renderer: a path tracer, with its own filter to clean up the noise.

What it didn't write: numpy, scipy, shapely and a few small libraries for the math and the letters,
[slangpy](https://github.com/shader-slang/slangpy) for talking to the graphics card, ffmpeg for the video files, and the
fonts.

The amazing prompter was [justmazz](https://justmazz.com), working in [omp](https://omp.sh) and
[Tern](https://stencil.so/tern).

## Run it

You need:

- a graphics card with Vulkan ray tracing
- [uv](https://docs.astral.sh/uv/), which installs Python and everything else by itself
- [ffmpeg](https://ffmpeg.org) on your PATH

It has only ever run on Windows 10 with an RTX 3080 Ti.

```sh
uv run python render/film.py list                      # every shot and when it's on
uv run python render/film.py still d33 --at 254.6      # one picture, at beat 254.6 of the song
uv run python render/film.py sheet d09 d35             # eight pictures of each of these doors
uv run python render/film.py preview 236 250           # a small draft between two beats, or "all"
uv run python render/film.py render                    # the 4K film, about two and a half hours on that card
uv run python render/film.py web                       # small copies for a web page
```

Everything lands in `out/`. The 4K render works in short pieces and keeps them, so you can stop it and pick it up later, and
changing one door only renders that door again.

## The song isn't in here

The recording isn't ours to share. Without it everything still runs, but the film only gets its crackling fireplace.

To hear the music, get the audio from [deckard's post](https://x.com/slimer48484/status/2097752569212756134) and save it as
`audio/song.m4a`. The timing only fits that recording, which is 2:36 long.

## Where things are

| Folder | What's in it |
|---|---|
| `doors/` | the scenes, one class per door |
| `render/` | the path tracer (`trace.slang`), the look of the picture (`film.slang`), the modeling tools, the nutcracker (`props.py`) and the fireplace sound (`sound.py`) |
| `timing/` | the beat every syllable is sung on (`lyrics.py`), and the tools that measured it |

Two places to start reading:

- [Door 35](doors/h32_36.py#L1023) sings "Hundred thousand GPU". The field has exactly 100,000 graphics cards in it, and the
  code refuses to run if it doesn't.
- [Door 31](doors/g26_31.py#L1192) sings "Just transformers all the way", except the singer stutters: "Just trans- tra-
  transformers -ormers all the way". So the cuckoo clock jams.

## How it was made

Claude can't hear, so it timed the words by looking at pictures of the sound, and a human with ears caught what it missed.
It built the tools, the opening, the choruses, the ending and the first four doors. Parallel copies of the same model built
the other doors from its briefs.

## Credits and license

- **Song:** the Claude-Pop version by [deckard](https://x.com/slimer48484/status/2097752569212756134), made with Suno
- **Words:** osmarks and MusicPerson, with lines from the EleutherAI Discord and an older Claude.
  [osmarks explains them here](https://docs.osmarks.net/hypha/p(doom)_song_objectively_correct_interpretation)

The code is under the [MIT license](LICENSE). That doesn't cover the lyrics, which belong to the people who wrote them. The
fonts are under the SIL Open Font License, and each one's license is next to it in `fonts/`.
