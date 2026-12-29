<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/hidden-space-xyz/hidden-space-xyz/main/assets/dark/hero-lyricly.svg" />
    <img src="https://raw.githubusercontent.com/hidden-space-xyz/hidden-space-xyz/main/assets/light/hero-lyricly.svg" width="100%" alt="Lyricly. Turn a song and its lyrics into a cinematic video." />
  </picture>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python_3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img alt="NVIDIA CUDA" src="https://img.shields.io/badge/NVIDIA_CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
  <img alt="FFmpeg" src="https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/GPL--3.0-red?style=for-the-badge&logo=gnu&logoColor=white" />
</p>

<p align="center">
  <a href="https://sonarcloud.io/summary/overall?id=hidden-space-xyz_Lyricly">
    <img alt="Security" src="https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fsonarcloud.io%2Fapi%2Fproject_badges%2Fmeasure%3Fproject%3Dhidden-space-xyz_Lyricly%26metric%3Dsecurity_rating&query=%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%5Blast%28%29%5D&label=Security&style=for-the-badge&logo=sonarqubecloud&logoColor=white&color=126ED3" />
  </a>
  <a href="https://sonarcloud.io/summary/overall?id=hidden-space-xyz_Lyricly">
    <img alt="Reliability" src="https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fsonarcloud.io%2Fapi%2Fproject_badges%2Fmeasure%3Fproject%3Dhidden-space-xyz_Lyricly%26metric%3Dreliability_rating&query=%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%5Blast%28%29%5D&label=Reliability&style=for-the-badge&logo=sonarqubecloud&logoColor=white&color=126ED3" />
  </a>
  <a href="https://sonarcloud.io/summary/overall?id=hidden-space-xyz_Lyricly">
    <img alt="Maintainability" src="https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fsonarcloud.io%2Fapi%2Fproject_badges%2Fmeasure%3Fproject%3Dhidden-space-xyz_Lyricly%26metric%3Dsqale_rating&query=%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%5Blast%28%29%5D&label=Maintainability&style=for-the-badge&logo=sonarqubecloud&logoColor=white&color=126ED3" />
  </a>
</p>

# 🌘 Lyricly

**Lyricly turns a song and its lyrics into a cinematic lyric video, rendered on your own GPU.**

Give it an audio file and a text file. It finds when each word is sung, writes a script that decides how the words
enter and leave, and renders a video of up to 4K at 60 fps: a total eclipse over a lake, a summit in the snow or a ship
stranded in the desert, whose light and weather follow the intensity of the song.

<p align="center">
  <img width="100%" alt="Four frames of the example, from the calm opening to the burning finale" src="docs/images/example.jpg" />
</p>

## Features

- **Word by word** — Demucs isolates the voice, Whisper transcribes it and the real lyrics are aligned to it
- **Automatic script** — Typefaces, rows, entrances and exits are chosen for you, in a text file you can edit
- **Transitions with the mood of the song** — In the calm parts the words are written, float or fade slowly; in the intense ones they strike at once and explode
- **A scene that reacts** — Waves, fire and colour, or wind, snow, sand and lightning, follow the sections of the song; drums and voice move the light and the camera
- **Three backgrounds** — An [eclipse over a lake](docs/configuration.md#eclipse_lake), [mountains where a blizzard rises](docs/configuration.md#blizzard_peaks) and [a stranded ship that the wind takes apart](docs/configuration.md#shipwreck_dunes)
- **A title in the stars** — A shooting star crosses the sky, its dust settles into the name of the song and the wind carries it away
- **A thumbnail to match** — One command draws the cover of the video in 4K, with the title in the middle of its own background
- **Words in the scene** — The corona lights them, the water reflects them, and a tag in the lyrics makes them burn, shatter, freeze, drip or turn to dust
- **Procedural picture** — Everything except the silhouettes of the reeds is computed on the GPU, with no stock footage and no image generator
- **Free and open source** — Forever

## Getting started

You need Python 3.11 or later, [FFmpeg](https://ffmpeg.org/download.html) in the `PATH` and an NVIDIA card with
CUDA, from the GeForce RTX 40 series onwards.

Install the CUDA build of PyTorch first, with the command that
[pytorch.org](https://pytorch.org/get-started/locally/) gives for your system. Then:

```bash
git clone https://github.com/hidden-space-xyz/Lyricly.git
cd Lyricly
pip install -e ".[analysis]"
```

The `analysis` extra adds Demucs and faster-whisper, whose models take a few gigabytes and are downloaded the first
time they are used. Without it you can still render projects that already have their `input/timing.json`, such as the
example: the opening of Lord Byron's *Darkness* (1816) over a synthesized instrumental.

```bash
python examples/darkness/synthesize.py
lyricly make examples/darkness
```

## Usage

Create a project with your song and its lyrics, and make the video:

```bash
lyricly new "songs/My Song" --audio my-song.wav --lyrics my-lyrics.txt
lyricly make "songs/My Song"
```

Each song has its own folder, named after its title, with two folders inside: `input`, with the audio, the lyrics and
the files you can edit, and `output`, with everything that Lyricly generates. The result is
`songs/My Song/output/My Song.mp4`. The lyrics are plain text, with one verse per line and a blank line
between stanzas. You can set the intensity of each part with `[SOFT]`, `[NORMAL]`, `[INTENSE]` or `[VERY INTENSE]`;
without those tags it is measured from the music:

```text
[SOFT]
First verse of the song
Second verse of the song

[INTENSE]
First verse of the chorus
```

No word has an effect unless you ask for it, with tags right after the word. Here only the second "cold" turns blue
and freezes over:

```text
The cold wind blew all night
And left me in the cold<ice,freeze>
```

`make` runs every stage in a row. Add `--resolution`, `--fps` or `--preset` to choose the
[size, frame rate and codec](docs/configuration.md#video-options) of the video. To refine the result, run them one by one:

| Command                                  | What you can do                                                      | Writes                           |
| ---------------------------------------- | -------------------------------------------------------------------- | -------------------------------- |
| `lyricly analyze <project>`              | Time the words and measure the music                                 | `input/timing.json`              |
| `lyricly script <project>`               | Get a first script, ready to edit                                    | `input/script.txt`               |
| `lyricly stills <project> 12 47.5`       | See single frames, at the seconds you choose                         | `output/work/stills/`            |
| `lyricly preview <project> 22-39 98-112` | Watch some fragments, joined with crossfades, before the whole video | `output/<project>-preview.mp4`   |
| `lyricly render <project>`               | Render the whole video                                               | `output/<project>.mp4`           |
| `lyricly thumbnail <project>`            | Draw the [thumbnail](docs/configuration.md#thumbnail) of the video   | `output/<project>-thumbnail.png` |

A verse of the script looks like this:

```text
@in:gust @font:playfair @out:glass Every window | in the house / fell into | the cold sea
```

[docs/script-format.md](docs/script-format.md) describes the directives, the transitions, the typefaces, the word tags and their effects, and
[docs/configuration.md](docs/configuration.md) the settings, curves and events of each song.

> [!NOTE]
> - The picture is always 16:9. The code is ready to [add more backgrounds](docs/architecture.md#adding-a-background).
> - The included typefaces are only sure to cover the Latin alphabet.
> - Choirs, heavy vocal effects and very fast delivery may need corrections in `input/timing.json`.

## Technology

| Area     | Built with                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------ |
| Analysis | Demucs for the voice and the drums, Whisper large-v3 through faster-whisper for the words        |
| Picture  | PyTorch and CUDA kernels: ray-marched clouds, eroded mountains, dunes that travel, a spectral ocean surface and compositing in linear light |
| Text     | Pillow, with eleven open typefaces included                                                      |
| Video    | FFmpeg, with H.264, or 10-bit H.265 or AV1, from NVENC ([options](docs/configuration.md#video-options)) |
| Design   | A frame depends only on its time, except for the grain, so segments render in separate processes |

[docs/architecture.md](docs/architecture.md) explains how the code is organised and how a frame is made.

## Get involved

- **Improve it** — [Report bugs or suggest features](https://github.com/hidden-space-xyz/Lyricly/issues) or, to work on the code, start with [docs/architecture.md](docs/architecture.md)

## License

Free software, released under the [GNU General Public License v3.0](LICENSE). The included typefaces remain under the
[SIL Open Font License 1.1](src/lyricly/assets/fonts/OFL.txt). Make sure you have the rights to the songs and the
lyrics that you use.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/hidden-space-xyz/hidden-space-xyz/main/assets/dark/tide-lyricly.svg" />
    <img src="https://raw.githubusercontent.com/hidden-space-xyz/hidden-space-xyz/main/assets/light/tide-lyricly.svg" width="100%" alt="" />
  </picture>
</p>
