# Architecture

```text
audio + lyrics.txt ──analysis──▶ timing.json, features.npz
                                     │
                                autoscript ──▶ script.txt ◀── edited by hand
                                                   │
                                                   │◀── word tags of lyrics.txt
                                                   │
                                   text (masks, layout)
                                                   │
                       timeline ──────────▶ render ──▶ video
```

| Module | Responsibility |
| --- | --- |
| `cli.py` | Commands |
| `project.py` | Paths and settings of a song folder |
| `script.py` | Reads the lyrics with their word tags and the script, and merges them with the timing |
| `autoscript.py` | Writes a first script |
| `timeline.py` | Curves and events along the song |
| `ffmpeg.py` | Audio conversion, encoding and joining |
| `geometry.py` | Composition, resolution and frame rate |
| `analysis/` | Stems, transcription, alignment and musical features |
| `text/` | Typefaces, word masks and layout |
| `render/` | The picture |

## Analysis

1. `separation.py` splits the song with Demucs into vocals and drums.
2. `transcription.py` transcribes the vocals with Whisper.
3. `alignment.py` matches the lyrics with the transcription. Words that Whisper missed share the gap between their neighbours.
4. `transcription.py` aligns the real lyrics to the audio again, verse by verse, and `alignment.py` reconciles both timings.
5. `music.py` measures energy, bass, voice, drum hits and notes.

## Text

`masks.py` draws each word at a large size. `layout.py` tries row groupings, gaps and sizes for every verse and keeps the one that best fills the visible half of the disc, using the outline of the ink so that rows interlock without touching. Both steps are skipped while the words, their styles, the fonts and this code stay the same.

## Render

`scene.py` composes each frame in linear light:

1. `sky.py`: stars, ray-marched clouds and meteors.
2. `eclipse.py`: corona, flames and prominences.
3. `lyrics.py` computes the state of each word from its entrance, its effect and its exit, and `word_shapes.py` turns that state into pixels.
4. `water.py`: a spectral ocean surface that reflects everything above.
5. `scene.py`: reeds, sparks, camera shake, glow, tone mapping and grain.

Positions and lengths are measured in units of a 1920x1080 frame. `frame.density` in `geometry.py` says how many pixels each unit takes, and `pixel_centers`, `sample_image` and `gaussian_blur` in `core.py`, `DENSITY` in the kernels and `splat` in `common.cu` apply it, so new drawing code should go through them.

Almost everything is drawn by CUDA kernels in `render/kernels/`, grouped in `.cu` files by part of the picture; only the word effects that bend or change the ink still combine PyTorch operations. PyTorch compiles them with NVRTC when a scene is created, with the constants that Python passes as macros, so the CUDA toolkit is not needed. One kernel replaces hundreds of small PyTorch operations, whose launches cost more than their work.

A frame depends only on its time, except for the film grain. That is what allows `driver.py` to render segments in separate processes and join them without visible seams.

## Adding a word effect

1. Add its name to `EFFECTS` in `script.py`.
2. Handle it in `Lyrics.effect` in `render/lyrics.py`, changing the state of the word over time.
3. If it needs a new kind of drawing, add a value to `NEUTRAL` in `render/word_shapes.py` and use it in `deform`, `sample` or `shade`.
4. Describe it in [script-format.md](script-format.md).
