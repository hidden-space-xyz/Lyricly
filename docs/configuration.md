# Configuration

## Project folder

Each song has a folder named after its title, such as `songs/My Song`, with an `input` folder and an `output` folder.

| File | Contents |
| --- | --- |
| `input/song.toml` | Settings |
| `input/song.wav` | The song, in any format that FFmpeg and libsndfile can read, such as WAV, FLAC or MP3 |
| `input/lyrics.txt` | Lyrics, with the [tags](script-format.md#word-tags) of the words that have a style or an effect |
| `input/timing.json` | Start and end of each word, in seconds |
| `input/script.txt` | How each verse is shown |
| `output/<project>.mp4` | The video |
| `output/<project>-preview.mp4` | The last preview |
| `output/<project>-thumbnail.png`, `.jpg` | The [thumbnail](#thumbnail) |
| `output/work/` | Intermediate files, which can be deleted: they are created again when needed |

If you delete `output/work/`, run `lyricly analyze` before rendering again.

## song.toml

Only `audio` is required. Its path is relative to the `input` folder.

```toml
title = "My song"
artist = "My name"
audio = "song.wav"
language = "en"
background = "eclipse_lake"
calm = true

[vocals]
start = 22.4
end = 181.0
```

| Setting | Meaning |
| --- | --- |
| `title` | Title shown at the beginning and in the metadata of the video; the name of the folder when omitted |
| `artist` | Name that signs the [thumbnail](#thumbnail); without it, the thumbnail only has the title. `lyricly new` writes it with `--artist` |
| `language` | Language code of the lyrics; detected when omitted |
| `background` | Background of the video: `eclipse_lake`, a total eclipse over a lake, which is the default, `blizzard_peaks`, a summit in the snow where a blizzard rises, or `shipwreck_dunes`, a wooden ship stranded in the desert that the wind takes apart plank by plank |
| `linger` | Seconds that the words with an effect can stay after their verse, so that the effect is seen, unless the next verse needs their place; 0 when omitted. Some effects take a little longer by themselves |
| `calm` | `true` to keep the movement of the words to a minimum: each verse leaves as a whole and the words are written one at a time. `false` when omitted; `lyricly new` sets it to `true` |
| `thumbnail_time` | Second of the song that the [thumbnail](#thumbnail) shows; each background chooses one when omitted |
| `vocals.start`, `vocals.end` | Start of the first word and end of the last one, when the analysis gets them wrong. They are applied by `analyze` |

### Curves

The scene follows curves that are derived from the sections. Each background has its own, except `fade`, which is common to all and is 0 when the picture is black. The `[curves]` table replaces any of them with a list of `[seconds, value]` points, joined with smooth easing:

```toml
[curves]
wind = [[0, 0.6], [60, 2.5], [120, 0.6]]
```

#### eclipse_lake

| Curve | Controls | From soft to very intense |
| --- | --- | --- |
| `swell` | Height of the waves | 0.07 to 1.3 |
| `fire` | Flames, sparks and camera tremor | 0 to 1.28 |
| `heat` | Colour: blue at 0, white at 0.4, orange at 0.8 and red at 1 | 0 to 1 |
| `silt` | Mud stirred up in the water | 0 to 1 |
| `clouds` | Cloud cover | 0.34 to 0.55 |
| `wind` | Clouds, reeds and dust | 0.6 to 3.7 |
| `light` | Brightness of the corona | 1 to 1.22 |
| `zoom` | Size of the corona | 1 to 1.06 |

#### blizzard_peaks

| Curve | Controls | From soft to very intense |
| --- | --- | --- |
| `storm` | Flakes, gusts of powder, snow blown off the crests, darkness of the sky and how much the camera shakes | 0.08 to 1.18 |
| `wind` | Speed of the wind in metres per second, which carries the snow and bends the firs | 1.4 to 47 |
| `clouds` | Cloud cover | 0.30 to 0.64 |
| `light` | Brightness of the moon behind the summit | 1 to 0.86 |
| `push` | How far the camera has moved towards the summit | 0 to 1 |

#### shipwreck_dunes

| Curve | Controls | From soft to very intense |
| --- | --- | --- |
| `storm` | Sand in the air and running over the ground, how much of the sky it hides and how much the camera shakes | 0.06 to 1.30 |
| `wind` | Speed of the wind in metres per second, which carries the sand, pushes the dunes and carries off what comes loose from the ship | 4.5 to 35 |
| `clouds` | Cloud cover | 0.24 to 0.56 |
| `light` | Brightness of the moon | 1 to 0.88 |
| `push` | How far the camera has moved towards the ship | 0.3 to 1 |
| `trickle` | Threads of sand that pour from the ship | 1 to 0 |
| `damage` | How much of what the ship will lose has already been lost | Does not depend on the intensity: it goes from 0 at the first verse to 1 after the last one |

The ship is sound when the song begins, with its deck, its cabin and the bare mast that once carried a sail, and `damage` takes it apart plank by plank until its ribs are left. It breaks all along the song and much faster in the intense sections, where the storm tears the planks off on the drum hits. Some parts have their own moment: the roof of the cabin when `damage` is 0.30, its walls at 0.46, 0.60 and 0.74, the lid of the hatch at 0.52 and the bowsprit at 0.68.

Every piece that comes loose moves as a real one would. It opens around its last nails, and its weight and the wind decide the rest: in a storm it is lifted, tumbles, hits the mast or the sand and rolls away, and in the calm it hangs from a nail for a while and falls next to the hull or into the hold. The ribs break too, once they have lost the planks that were nailed to them. None disappears: they stay where they stop until the sand slowly covers them, and move again when they lose their support or a storm is strong enough.

The wind is always seen, even under a clear sky: in the ropes and in the sand that runs over the ground. A great dune crosses the picture behind the ship while the song lasts. It is born low and grows on the way, as fast as the wind that carries its sand.

It is a dark night, lit only by an almost full Moon: bluish in the calm and ochre behind the sand of the storms.

The storm waits for the first verse, however long the intro is.

### Events

The `[events]` table replaces the automatic one-off events. All the backgrounds have `title` and `shooting_stars`; `eclipse_lake` and `blizzard_peaks` also have `lightning`, and the others are only in `eclipse_lake`. An empty list removes them.

```toml
[events]
drops = [1.1, 2.5, 4.3]
lightning = [[159.0, 1560, 1700]]
light_beams = [[61.9, 67.4]]
```

| Event | Each entry | Automatic |
| --- | --- | --- |
| `title` | `[start, end]` of the title of the song. The dust of a shooting star writes it in the sky and the wind carries it away before `end`. If no star of `shooting_stars` passes within a second of `start`, one is added | Intro, when the first word is sung after second 7 |
| `drops` | Second at which a drop falls on the lake | Notes of the intro and the outro |
| `shooting_stars` | `[second, x0, h0, x1, h1, duration, tail]`: from `x0, h0` to `x1, h1`, in pixels from the centre of the frame and from the horizon | Intro, outro and long calm sections |
| `lightning` | `[second, x0, x1]`: horizontal pixel at the top and at the horizon, or at the crest in `blizzard_peaks` | Very intense sections, and also the intense ones in `blizzard_peaks`, where each bolt falls on the closest drum hit |
| `light_pulses` | Second at which the corona brightens | None |
| `light_beams` | `[start, end]` of a vertical beam that divides the disc | None |

## Thumbnail

`lyricly thumbnail` draws the cover of the video: its own background at its most intense, with the title in the middle and `artist`, small, in the bottom left corner.

```
lyricly thumbnail "songs/My Song"
```

The title has the same typeface, size and place in every song, so that the thumbnails of a channel look like a series, and it is the background that is composed around it:

| Background | Thumbnail |
| --- | --- |
| `eclipse_lake` | The eclipse on fire, a little larger so that the title fits inside the disc, with a bolt on one side |
| `blizzard_peaks` | The summit on a blue night, with the snow of the blizzard and a bolt on one side |
| `shipwreck_dunes` | A huge Moon over the title and the remains of the ship under it, in the ochre light of a storm |

A title that is too wide takes two rows, and it only gets smaller when two are not enough. It also goes up a little when one of its letters would touch the water.

The weather and the light do not depend on the song. What changes with the moment is the shape of the waves, the clouds and the snow, and how much of the ship is left. To choose another one, try it with `--time` and keep the one that you like in `thumbnail_time`:

```
lyricly thumbnail "songs/My Song" --time 113.5 --resolution 720p
```

The size is 4K unless you ask for another `--resolution`. The PNG keeps the full quality and the JPEG weighs less than 2 MB, which is the limit of some video sites.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `LYRICLY_FFMPEG` | Path of the FFmpeg executable. By default it is looked for in the `PATH`, and then in `.tools/ffmpeg` of the current folder |
| `LYRICLY_WHISPER` | Name or folder of the faster-whisper model. By default, `.tools/whisper-large-v3` of the current folder if it exists, or `large-v3` |

## Video options

`preview`, `render` and `make` accept these options, which can be combined:

| Option | Values | Default |
| --- | --- | --- |
| `--resolution` | `720p` (HD), `1080p` (Full HD), `1440p` (Quad HD) or `4k` (4K UHD) | `1080p` |
| `--fps` | `60` or `30` | `60` |
| `--preset` | `h264`, `h265` or `av1` | `h264` |

```
lyricly render "songs/My Song" --resolution 4k --fps 30 --preset av1
```

The picture is drawn at the chosen resolution, not enlarged, and the composition and the animation are the same with any of them. `stills` also accepts `--resolution`.

### Codec presets

The three presets encode with NVENC and are set to a similar quality:

| Preset | Codec | Colour | Quality | When to use it |
| --- | --- | --- | --- | --- |
| `h264` (default) | H.264 | 8 bits | `cq 21` | Uploading and sharing: it plays almost everywhere |
| `h265` | H.265 (HEVC) | 10 bits | `cq 21` | Devices that play H.265 but not AV1 |
| `av1` | AV1 | 10 bits | `cq 26` | The smallest file |

With 10 bits the gradients of the dark sky are smoother.

All of them need NVENC, which every GeForce RTX 40 or later includes.

## Performance

A song is rendered in segments of up to 55 seconds, two at a time. Use `--jobs 1` if the graphics card runs out of memory.
