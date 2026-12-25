# Script format

Two files decide how the lyrics are shown: `input/script.txt` describes the verses, and the [word tags](#word-tags) of `input/lyrics.txt` give a style or an effect to single words. `words`, `stills`, `preview` and `render` read both.

`lyricly script` writes a first version of `script.txt`. It has one verse per line and one line per verse of `lyrics.txt`, with exactly the same words but without their tags. Blank lines are ignored.

```text
[INTENSE]
@in:gust @font:playfair @out:glass Every window | in the house / fell into | the cold sea
```

## Sections

A line in brackets sets the intensity from there on: `[SOFT]`, `[NORMAL]`, `[INTENSE]` or `[VERY INTENSE]`. It drives the weather, the fire, the water and the colour of the scene: blue when it is soft, white when it is normal, orange when it is intense and red when it is very intense.

## Rows

- ` | ` starts a new row.
- ` / ` starts a new row too, and marks the half of the verse. It can appear once per verse.

Both need a space on each side. Rows are only a proposal: when a verse fills its area better that way, the layout joins the rows of the same half.

## Directives

They go before the words, in any order, and are all optional.

| Directive | Meaning | Default |
| --- | --- | --- |
| `@in:` | Entrance | `mist` |
| `@out:` | Exit | `mist` |
| `@font:` | Typeface, or one per half: `@font:allura/cormorant` | `cormorant` |
| `@invisible` | The first half turns invisible when it ends and only its reflection remains | |

**Entrances.** Calm: `write`, `mist`, `phrase` (row by row), `emerge` (from the water), `pop`, `slide`. Violent: `slam`, `charge`, `gust`, `erupt`.

**Exits.** `mist`, `wind`, `fall`, `dust`, `ash`, `glass`, `threads`, `water`, `hollow`.

**Typefaces.** Calligraphic: `alexbrush`, `allura`, `parisienne`, `greatvibes`, `petitformal`. Italic: `cormorant`, `caslon`, `lora`, `playfair`, `playfair-black`, `bodoni`, `bodoni-black`. Capitals: `cinzel`, `cinzel-black`.

## Word tags

Tags go in `lyrics.txt`, in angle brackets right after a word and its punctuation, separated by commas and without spaces:

```text
Every window<shout,shatter> in the house fell into the cold<ice,freeze> sea
```

A word takes one style, one effect or both. Each tag changes only the word that carries it, not its repetitions, and a word without tags has no style and no effect.

Tags can be added, changed or removed at any time: the next `stills`, `preview` or `render` uses them, without running `analyze` or `script` again.

### Styles

| Tag | Look |
| --- | --- |
| `script` | Calligraphic and golden |
| `accent` | Orange, in the typeface of the verse |
| `shout` | Heavy capitals |
| `ice` | Pale blue |

### Effects

| Tag | The word… |
| --- | --- |
| `approach` | grows from far away |
| `bars` | is locked behind bars |
| `bend` | bends down under its weight |
| `blackout` | turns the scene dark until the verse ends |
| `burn` | burns away |
| `claw` | is torn by three claw marks |
| `clear` | comes into focus |
| `coin` | spins like a tossed coin |
| `crack` | cracks |
| `dazzle` | goes out of focus |
| `double` | splits into two ghosts |
| `drip` | melts and drips |
| `drop` | falls heavily into place |
| `dust` | turns to dust |
| `early` | appears before it is sung |
| `echo` | repeats upwards |
| `ember` | glows like an ember |
| `engrave` | fills up from its outline |
| `evaporate` | evaporates |
| `fall` | falls into the water |
| `flicker` | flickers |
| `flip` | turns around its vertical axis |
| `focus` | stays sharp while the others blur |
| `freeze` | freezes over |
| `gather` | forms out of dust |
| `grow` | grows slightly |
| `heartbeat` | beats |
| `hide` | hides below its line |
| `hollow` | is left as an outline |
| `lift` | rises like a cloth in the wind |
| `open` | opens like a door |
| `push` | is pushed aside |
| `recede` | moves away |
| `resist` | starts to unravel and recovers |
| `ripple` | ripples like water |
| `shatter` | breaks into pieces |
| `shine` | is crossed by a gleam |
| `shrink` | shrinks |
| `sink` | sinks |
| `smear` | is smeared sideways |
| `spin` | turns around its horizontal axis |
| `split` | is cut in two |
| `squeeze` | is squeezed |
| `stain` | spreads like ink |
| `strike` | is crossed out |
| `threads` | unravels |
| `tremble` | trembles |
| `unmirror` | loses its reflection |
| `wave` | waves like a flag |

## Changing the lyrics

The words of the script must match `lyrics.txt` and `timing.json`. After changing the words of `lyrics.txt`, and not only their tags, run `lyricly analyze --force`, which repeats the whole analysis, and then either edit the script or replace it with `lyricly script --force`.

To correct the time of a word, edit its `start` and `end`, in seconds, in `timing.json`.
