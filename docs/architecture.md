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
              timeline, animation ─────────▶ render ──▶ video
```

| Module | Responsibility |
| --- | --- |
| `cli.py` | Commands |
| `project.py` | Paths and settings of a song folder |
| `script.py` | Reads the lyrics with their word tags and the script, and merges them with the timing |
| `autoscript.py` | Writes a first script |
| `timeline.py` | Sections of the song and base of the curves and events of each background |
| `ffmpeg.py` | Audio conversion, encoding and joining |
| `geometry.py` | Units, resolution and frame rate |
| `easing.py` | Easing curves |
| `analysis/` | Stems, transcription, alignment and musical features |
| `text/` | Typefaces, word masks and layout |
| `animation/` | Entrances, effects and exits of the words |
| `render/` | What all the backgrounds share to draw the picture |
| `backgrounds/` | The backgrounds, one per folder |

## Analysis

1. `separation.py` splits the song with Demucs into vocals and drums.
2. `transcription.py` transcribes the vocals with Whisper.
3. `alignment.py` matches the lyrics with the transcription. Words that Whisper missed share the gap between their neighbours.
4. `transcription.py` aligns the real lyrics to the audio again, verse by verse, and `alignment.py` reconciles both timings.
5. `music.py` measures energy, bass, voice, drum hits and notes.

## Text

`masks.py` draws each word at a large size. `layout.py` tries row groupings, gaps and sizes for every verse and keeps the one that best fills the area that the background leaves for the words, using the outline of the ink so that rows interlock without touching. Both steps are skipped while the words, their styles, the fonts, the area and this code stay the same. `masks.py` also draws the title, in up to three rows, when a scene is created, and the texts of the thumbnail.

## Animation

`animation/` says what each word does over time, without drawing anything. `entrances.py`, `effects.py` and `exits.py` have one function per name of the script or the lyrics, which changes the state of the word: its position, its size, its blur, how burnt it is. The names that the script accepts come from there. `tempo.py` has the pace of the entrances and exits in each section, and decides when each word leaves, so that it is gone before the next verse needs its place. The effects always run at the same pace.

## Render

`render/` has what all the backgrounds share:

| Module | Responsibility |
| --- | --- |
| `driver.py` | Stills, thumbnails, previews and whole songs, split between processes |
| `scene.py` | `Scene`, the base of every background |
| `night.py` | `NightScene`, the base of the backgrounds under the stars: sky, title and camera tilt |
| `lyrics.py` | Computes the state of each word at an instant and composes the layer of the words and the layer of their reflection |
| `word_shapes.py` | Turns the state of a word into pixels |
| `word_looks.py` | Deformations, textures and ways of breaking apart, drawn by `kernels/looks.cu` |
| `lens.py` | Camera shake, heat haze, glow, tone mapping, grain and conversion to the format of the encoder |
| `rhythm.py` | Drums and voice as curves |
| `rig.py` | Movement of a camera held by hand: its pulse, the gusts, the drums and the thunder |
| `sky.py` | Stars, ray-marched clouds, meteors and lightning |
| `title.py` | The title of the song, written in the sky with the dust of a meteor |
| `thumbnail.py` | `Thumbnail`, which turns the scene of a background into the cover of the video: the title, the signature, the grading and the image files |
| `core.py` | Camera, noise, blur and image sampling |
| `kernels/` | Shared CUDA kernels |

Positions and lengths are measured in units of a 1920x1080 frame. `frame.density` in `geometry.py` says how many pixels each unit takes, and `pixel_centers`, `sample_image` and `gaussian_blur` in `core.py`, `DENSITY` in the kernels and `splat` in `common.cu` apply it, so new drawing code should go through them.

Almost everything is drawn by CUDA kernels, grouped in `.cu` files by part of the picture. PyTorch compiles them with NVRTC when a scene is created, with the constants that Python passes as macros, so the CUDA toolkit is not needed. One kernel replaces hundreds of small PyTorch operations, whose launches cost more than their work.

A frame depends only on its time, except for the film grain. That is what allows `driver.py` to render segments in separate processes and join them without visible seams.

## Backgrounds

Each folder of `backgrounds/` is a background, and its name is the value of `background` in `song.toml`. `eclipse_lake` is organised like this:

| File | Contents |
| --- | --- |
| `__init__.py` | What the rest of the program needs to know: `AREA` and `Timeline` |
| `composition.py` | Height of the water, size of the disc and room for the title |
| `timeline.py` | Curves and events |
| `palette.py` | Colours of each intensity |
| `scene.py` | Composes each frame, with the reeds and the sparks |
| `eclipse.py` | Corona, flames and prominences |
| `water.py` | A spectral ocean surface that reflects everything above |
| `shore.py` | Hills and forest |
| `thumbnail.py` | How the scene is composed for the thumbnail |
| `kernels/`, `assets/` | CUDA kernels and images that only this background uses |

`blizzard_peaks` has the same `__init__.py`, `composition.py`, `timeline.py`, `palette.py`, `scene.py` and `thumbnail.py`, and these files of its own:

| File | Contents |
| --- | --- |
| `terrain.py` | Raises and erodes the mountains and surveys what the camera sees of them, once, when the scene is created |
| `blizzard.py` | Snow blown off the crests, ray-marched gusts of powder and flakes at every distance |
| `trees.py` | Firs that bend with the wind |

`shipwreck_dunes` also has the six common files, and these:

| File | Contents |
| --- | --- |
| `plan.py` | Measures of the ship and of the maps of the ground, for Python and for the kernels |
| `dunes.py` | How far the dunes have travelled and the maps of the ground, which are drawn again in every frame |
| `texture.py` | Ripples of the sand, simulated once from the grains that the wind lifts and drops, and tone of its grains |
| `moon.py` | The Moon, with its seas and its brightest craters in their real places, lit by the Sun from one side |
| `ship.py` | State of every part of the ship, when it breaks and how it is at that moment |
| `debris.py` | What comes loose from the ship: a simulation of rigid bodies with weight, wind, nails and collisions, which runs once for the whole song when the scene is created |
| `storm.py` | Ray-marched dust, grains at every distance, the threads that pour from the ship, its splinters and the sand that every blow throws up |
| `kernels/dunes.cu`, `kernels/ship.cu`, `kernels/loose.cu` | Height of the sand, distance to the wood at any point and the loose pieces that a ray meets, included in the other kernels |

All of them extend `NightTimeline`, which places the title and the shooting stars and tilts the camera, and `NightScene`, which draws them.

### Adding a background

Create a folder in `backgrounds/`; nothing else has to be registered.

1. In `__init__.py`, define `AREA`, the shape that the words fill, and `Timeline`, a subclass of the one in `timeline.py`. Its `MOODS` are the curves that follow the intensity of the song, its `EVENTS` are the one-off events, and `place_events` gives them their automatic moments. `LEADS` says how many seconds before its end a section starts to change into the next one, when it is not the usual time. It can also define `SWAPS`, with the transitions that the automatic script uses here instead of others: over the desert, the words explode into sand and not into sparks. This file must not import PyTorch.
2. In `scene.py`, define `Scene`, a subclass of the one in `render/scene.py`, with a `draw` method that returns the picture in linear light.
3. If it has its own kernels, put them in a `kernels` folder with a `load` like the one of the lake. Its `include` compiles other files before each one, from the folder or from the ones that `render/kernels` shares: `view.cu`, with what a camera held by hand sees at each pixel, `lettering.cu`, which reads the layer of the words, and `relief.cu`, with the noise that shapes the ground.
4. In `thumbnail.py`, define `Thumbnail`, a subclass of the one in `render/thumbnail.py` and of the `Scene` of the background, which must be a `NightScene`. Its `CURVES` are the values that the curves have there, whatever the song does, `WIDTHS` the room that the title has and `LOOK` how the picture is graded. The title does not move: compose the background around it, and make `moment` return the second that suits it best. Without this file everything works except `lyricly thumbnail`.
5. Describe its curves, its events and its thumbnail in [configuration.md](configuration.md).

This is a complete background, with the words over a glow that follows the song:

```python
from ... import timeline
from ...text.area import HalfDisc

AREA = HalfDisc(floor=900, radius=700.0)


class Timeline(timeline.Timeline):
    MOODS = {"glow": (0.2, {"SOFT": (0.3, 0.4), "NORMAL": (0.5, 0.5), "INTENSE": (0.8, 0.9), "VERY INTENSE": (1.0, 1.0)})}
```

```python
import torch

from ...geometry import frame
from ...render import scene
from ...render.core import DEVICE


class Scene(scene.Scene):
    def draw(self, t):
        img = torch.full((3, frame.height, frame.width), 0.05 * self.level("glow", t), device=DEVICE)
        words, ink = self.lyrics.draw(t, heat=0.0), None
        if words is not None:
            ink, rows = words[0, 3], words.shape[2]
            img[:, :rows] = img[:, :rows] * (1 - ink) + words[0, :3]
        return self.lens.shake(self.black_out(img, t, ink), t, tremor=0.0, haze=0.0, rise=0.0)
```

`Scene` offers the words in `self.lyrics`, the drums and the voice in `self.rhythm`, noise textures in `self.n1`, `self.n2` and `self.n3`, and the curves through `self.level`. `self.lyrics.find` returns the words with an effect, for the backgrounds that react to them: the lake makes rings where a `drop` falls. If the words need a shape other than half a disc, add it to `text/area.py`, and if what falls from them can go further down than their area, set `WORDS_END` in `Scene`.

## Adding a word effect

1. Write a function in `animation/effects.py` with `@EFFECTS.add()`. Its name is the tag, and it changes the state `q` of the word `p` according to the clock `now`:

   ```python
   @EFFECTS.add()
   def sway(p, q, now):
       """Sway from side to side."""
       q["rot"] += 4 * math.sin(now.since * 3) * smoothstep(0.0, 0.5, now.since)
   ```

2. If moving, turning, scaling, blurring or fading the word is not enough, write a `Look` in `render/word_looks.py`, with a `key` that the effect sets in the state and the `stages` in which it acts, and give it its place in `LOOKS`. Each stage is a kernel called `<key>_<stage>` in `render/kernels/looks.cu`: `bend` moves the points where the word is read, `read` reads its ink, `tint` changes the ink or the colour, and `finish` acts after the blur. The effects, the entrances and the exits can share it.
3. If it needs time after the word is sung, give it a `linger`, and if it hits the rest of the verse, a `blow`: `@EFFECTS.add(linger=0.4, blow=0.2)`.
4. To draw more copies of the word, add them to `q["echoes"]`: the offset and the opacity of each one and, optionally, its scale, its blur and the other values of the state that change in it.
5. Describe it in [script-format.md](script-format.md).

Entrances and exits are added in the same way, in `animation/entrances.py` and `animation/exits.py`; both return the opacity of the word. Write them at the pace of a normal section, because `tempo.py` slows them down or speeds them up in the others. The effect of the word, if it has one, has already changed the state when they run, so they add to it instead of replacing it. To make `lyricly script` choose them, add them to `STYLES` in `autoscript.py`.
