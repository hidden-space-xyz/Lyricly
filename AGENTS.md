# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

Lyricly turns a song and its lyrics into a cinematic lyric video. It is a Python package with a CLI (`src/lyricly`) whose picture is drawn by CUDA kernels.

## Commands

Install the CUDA build of PyTorch first, then the package in editable mode. The `analysis` extra (Demucs, faster-whisper) is only needed to time new songs:

```bash
pip install -e ".[analysis]"
```

There is no test suite, linter or CI. A change is checked by rendering, and `examples/darkness` is the project to do it with: it already has its `timing.json`, so it needs neither the `analysis` extra nor any model.

```bash
python examples/darkness/synthesize.py
lyricly analyze examples/darkness
lyricly stills examples/darkness 12 30 --resolution 720p
lyricly preview examples/darkness 22-30 --resolution 720p --fps 30
```

The first two commands only have to be run once. `stills` is the fastest check and writes to `output/work/stills/`; use `preview` for anything that moves. To try another background, change `background` in the `song.toml` of a copy of the example under `songs/`, which git ignores.

`lyricly make <project>` runs every missing stage and renders the whole video; `lyricly <command> --help` lists the options. Two commands are not in the README: `words` draws and lays out the words, which `stills`, `thumbnail`, `preview` and `render` already do when needed, and `clip` renders one fragment in the current process.

Rendering needs an NVIDIA GPU from the RTX 40 series onwards and FFmpeg with NVENC. There is no CPU path and no fallback encoder, by design.

Run the commands from the root of the repository: `.tools/ffmpeg`, used when FFmpeg is not in the `PATH`, and `.tools/whisper-large-v3` are looked for in the current folder.

## Architecture

[docs/architecture.md](docs/architecture.md) has the module tables and the steps to add a background, a word effect or a transition. Read it before doing any of those. What follows is what is easy to break.

**Pipeline.** `analysis/` writes `input/timing.json` and `output/work/features.npz`; `autoscript.py` writes `input/script.txt`; `text/` draws word masks and lays them out in `output/work/words/`; `render/` and a background draw the frames. Each stage reads the files of the previous ones, so they can be run separately. `script.txt`, `lyrics.txt` and `timing.json` must have exactly the same verses and words: `merge_sources` in `script.py` joins them by position and raises an error otherwise.

**Files edited by hand.** `script.txt` and `timing.json` are generated once and then corrected by the user. `analyze --force` and `script --force` overwrite those corrections.

**A frame depends only on its time**, except for the film grain. `driver.py` splits a song into segments that separate `lyricly clip` processes render, and joins them without encoding again, so any state carried from one frame to the next shows up as a seam. What accumulates, such as the drift of the clouds or the debris of the ship, is computed for the whole song when the scene is created, with `TICKS` samples per second, and read with `self.tick(t)`. Random numbers come from generators with a fixed seed. Anything cached between frames must be forgotten in `Scene.reset`.

**Options of the video.** `preview`, `render` and `make` draw in separate `lyricly clip` processes, which only know what `_render_parallel` in `driver.py` passes to them. A new option that changes the picture must be added to `clip` and to that command, or the video will ignore it.

**Units.** Positions and lengths are in units of a 1920x1080 frame at any resolution. Convert them through `frame` in `geometry.py`, `pixel_centers` and `gaussian_blur` in `render/core.py`, or `DENSITY` and `splat` in the kernels. A raw pixel count looks right at 1080p and wrong at 720p or 4K, so check drawing changes at more than one resolution.

**Kernels.** `.cu` files are compiled with NVRTC each time a scene is created, through `load` in `render/kernels/__init__.py`, which puts `common.cu` and the Python constants, as macros, before each file. There is no build step. The tensors passed to a kernel must be contiguous, and its scalars must be Python `int` or `float`, matching the C signature in order and type. `load` uses private functions of `torch.cuda._utils`, so look there first if a new version of PyTorch breaks the rendering.

**PyTorch is imported late.** `cli.py`, `project.py`, `script.py`, `timeline.py`, `animation/`, `text/` and the `__init__.py`, `composition.py` and `timeline.py` of each background must not import it, because `Project` loads the background to validate `song.toml`.

**Everything is found by name.** The folders of `backgrounds/` are the values of `background`; the functions registered in `animation/` are the names that the script and the lyrics accept; the `MOODS` of a background, with `fade`, and its `EVENTS` are the only keys that `[curves]` and `[events]` accept. Two lists do have to be updated: `LOOKS` in `render/word_looks.py`, whose order is the order of drawing, and `STYLES` in `autoscript.py`, with the transitions that `lyricly script` chooses. So do the tables of [docs/script-format.md](docs/script-format.md) and [docs/configuration.md](docs/configuration.md). A new setting of `song.toml` goes in `SETTINGS` in `project.py` and is read in `Project.__init__`; without the second step it is accepted and ignored.

**Words.** An animation never draws: it changes the state `q` of a word, whose neutral values are `NEUTRAL` in `render/word_shapes.py`. The effect runs first and then the entrance and the exit, so these must add to the state or multiply it instead of replacing it. What moving, scaling, blurring or fading cannot do is a `Look` in `render/word_looks.py`, with one kernel per stage called `<key>_<stage>` in `render/kernels/looks.cu`.

**Cached layout.** `words_signature` in `cli.py` decides whether the masks and the layout are drawn again. It covers the words, their styles and typefaces, the `AREA` of the background, `geometry.py`, `text/` and the fonts. If the layout starts to depend on anything else, add it there.

**Thumbnails** reuse the `Scene` of the background through multiple inheritance (`class Thumbnail(thumbnail.Thumbnail, Scene)`), so changes to a scene also change its thumbnail.

## Conventions

- The code has no comments; what needs explaining goes in docstrings.
- Errors that the user can fix are raised as `LyriclyError`, which the CLI prints without a traceback, with a message that says what to do.
- `songs/`, `channel/`, `.tools/`, every `output/` folder and the audio and video files are ignored by git. Songs and their lyrics must never be added to it.
