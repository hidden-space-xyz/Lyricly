# Script format

Two files decide how the lyrics are shown: `input/script.txt` describes the verses, and the [word tags](#word-tags) of `input/lyrics.txt` give a style or an effect to single words. `words`, `stills`, `preview` and `render` read both.

`lyricly script` writes a first version of `script.txt`. It has one verse per line and one line per verse of `lyrics.txt`, with exactly the same words but without their tags. Blank lines are ignored.

```text
[INTENSE]
@in:gust @font:playfair @out:glass Every window | in the house / fell into | the cold sea
```

## Sections

A line in brackets sets the intensity from there on: `[SOFT]`, `[NORMAL]`, `[INTENSE]` or `[VERY INTENSE]`. It drives the weather and the camera. Over the lake it also drives the fire, the water and the colour: blue when it is soft, white when it is normal, orange when it is intense and red when it is very intense. In the mountains and in the desert the colours stay natural and what grows is the blizzard or the sandstorm.

It also sets the pace of the [transitions](#transitions).

## Rows

- ` | ` starts a new row.
- ` / ` starts a new row too, and marks the half of the verse. It can appear once per verse.

Both need a space on each side. Rows are only a proposal: when a verse fills its area better that way, the layout joins the rows of the same half.

## Directives

They go before the words, in any order, and are all optional.

| Directive | Meaning | Default |
| --- | --- | --- |
| `@in:` | Entrance, or one per half: `@in:flash/slam` | `mist` |
| `@out:` | Exit, or one per half: `@out:burst/whip` | `mist` |
| `@font:` | Typeface, or one per half: `@font:allura/cormorant` | `cormorant` |
| `@invisible` | The first half turns invisible when it ends and only its reflection remains | |

**Typefaces.** Calligraphic: `alexbrush`, `allura`, `parisienne`, `greatvibes`, `petitformal`. Italic: `cormorant`, `caslon`, `lora`, `playfair`, `playfair-black`, `bodoni`, `bodoni-black`. Capitals: `cinzel`, `cinzel-black`.

## Transitions

The same transition is slower in a soft section and faster in an intense one. In the calm sections the words also leave one after another, and in the intense ones all the words of a row leave at once. A word that is in the way of the next verse leaves in time, however little time there is.

In a [calm](configuration.md#songtoml) song, which is what `lyricly new` creates, a verse leaves as a whole instead, except for the rows that are in the way of the next one, which go a little before. In the intense sections all of it breaks at once when the next verse arrives. The words are also written one at a time.

`lyricly script` keeps to a few for each intensity, so that the movement does not distract from the lyrics: handwriting and soft blurs in the calm sections, and blows, fractures and explosions in the intense ones. The rest are there to be chosen by hand, and any of them can be used in any section.

| Entrance | The word… | Chosen when it is |
| --- | --- | --- |
| `write` | is drawn stroke by stroke, as if someone were writing it | soft |
| `mist` | condenses out of the mist | soft |
| `drift` | floats down like a feather | — |
| `phrase` | appears with its whole row and lights up when it is sung | normal |
| `emerge` | rises from the water | — |
| `water` | settles like a reflection | — |
| `dust` | comes together out of dust | — |
| `hollow` | shows its outline and fills up | — |
| `threads` | weaves itself out of loose threads | — |
| `pop` | swells into place | — |
| `slide` | slides in from one side | — |
| `rise` | comes up from behind its line | — |
| `turn` | swings around its vertical axis | — |
| `roll` | tips up around its horizontal axis | — |
| `slam` | hits the picture from the front | intense |
| `charge` | hits the picture with its whole row | — |
| `gust` | arrives carried by the wind | — |
| `whip` | shoots in from one side and springs back | — |
| `glass` | snaps together out of shards | intense |
| `flash` | appears whole and white-hot, and cools down | very intense |
| `erupt` | shoots up from below | — |
| `ash` | is born from its embers | — |
| `quake` | appears whole, shaking until it settles | very intense |

| Exit | The word… | Chosen when it is |
| --- | --- | --- |
| `mist` | dissolves into mist | soft, normal |
| `write` | vanishes stroke by stroke | — |
| `drift` | floats away like smoke | — |
| `ink` | curls up and fades like ink in water | — |
| `water` | sinks rippling | — |
| `dust` | turns to dust | normal |
| `hollow` | leaves only its outline | — |
| `threads` | unravels | — |
| `fall` | falls out of focus | — |
| `slide` | slides out to one side | — |
| `sink` | goes down behind its line | — |
| `turn` | swings around its vertical axis | — |
| `roll` | tips over around its horizontal axis | — |
| `wind` | is carried away by the wind | — |
| `ash` | burns away | — |
| `glass` | breaks into shards | intense, very intense |
| `whip` | recoils and is yanked out | — |
| `implode` | collapses into a point of light | — |
| `erupt` | shoots upwards | — |
| `burst` | explodes into sparks | intense, very intense |
| `sand` | explodes into sand, which the wind takes | intense and very intense, in the desert |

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
| `alarm` | turns red under the beam of a siren |
| `align` | starts as a double image and lines up |
| `approach` | grows from far away |
| `bars` | is locked behind bars |
| `bend` | bends down under its weight |
| `blackout` | turns the scene dark until the verse ends |
| `blink` | closes and opens like eyes |
| `breathe` | breathes slowly and leaves its breath in the cold air |
| `brim` | fills up until it spills over |
| `build` | rises floor by floor |
| `burn` | burns away |
| `bury` | sinks into the snow |
| `calm` | comes to rest until nothing moves |
| `candle` | glows by the light of a candle |
| `chain` | is closed under a chain |
| `circle` | is circled with a red pen |
| `claw` | is torn by three claw marks |
| `clear` | comes into focus |
| `climb` | climbs three steps |
| `coin` | spins like a tossed coin |
| `crack` | cracks |
| `crush` | is flattened under a weight |
| `dawn` | has the sun rise behind it |
| `dazzle` | goes out of focus |
| `double` | splits into two ghosts |
| `drip` | melts and drips |
| `drive` | drives in and brakes |
| `drop` | falls heavily into place |
| `drown` | goes under the water |
| `dust` | turns to dust |
| `early` | appears before it is sung |
| `echo` | repeats upwards |
| `elude` | slips away twice |
| `ember` | glows like an ember |
| `endless` | drifts away while a light runs along its strokes again and again |
| `engrave` | fills up from its outline |
| `engulf` | sinks into the sand |
| `erode` | is worn away by the wind, which leaves only a part |
| `evaporate` | evaporates |
| `explode` | swells and bursts, and shakes the verse |
| `fade` | fades until it is hardly there |
| `fall` | falls into the water |
| `fit` | locks its pieces into place, one by one |
| `flap` | goes through its letters like the board of a station |
| `flee` | runs away with the wind |
| `flicker` | flickers |
| `flip` | turns around its vertical axis |
| `focus` | stays sharp while the others blur |
| `forget` | loses its letters here and there |
| `freeze` | freezes over |
| `gather` | forms out of dust |
| `glare` | is blown out by too much light |
| `greet` | waves like a hand |
| `grow` | grows slightly |
| `hammer` | swings back and strikes the verse twice |
| `heartbeat` | beats |
| `hide` | hides below its line |
| `hollow` | is left as an outline |
| `implode` | collapses into itself and leaves its outline |
| `key` | turns like a key, in two clicks |
| `laugh` | jumps letter by letter |
| `lift` | rises like a cloth in the wind |
| `loop` | goes round a full loop |
| `marble` | turns into marble |
| `metal` | turns into steel |
| `mirage` | shimmers in the distance until it is hardly there |
| `mirror` | sees its own reflection |
| `miss` | loses one letter, which fades and leaves its gap |
| `multiply` | scatters small copies all around |
| `open` | opens like a door |
| `pierce` | is run through by a spear of light |
| `pile` | gathers copies that fall and pile up next to it |
| `project` | casts growing images of itself ahead |
| `push` | is pushed aside |
| `race` | beats faster and faster |
| `reach` | stretches towards something and falls short |
| `recede` | moves away |
| `replace` | has its letters replaced by others of new wood, one by one |
| `resist` | starts to unravel and recovers |
| `ripple` | ripples like water |
| `rust` | rusts |
| `sag` | droops with tiredness |
| `scan` | is measured by a line of light that leaves a ruler |
| `scramble` | loses its order until it cannot be read |
| `sew` | is sewn together along the cut that divides it |
| `shatter` | breaks into pieces |
| `shed` | runs away and leaves its empty outline behind |
| `shine` | is crossed by a gleam |
| `shrink` | shrinks |
| `shut` | loses the light as if a door closed on it |
| `sign` | is signed with a pen |
| `sink` | sinks |
| `slope` | tilts like a slope and slips down |
| `smear` | is smeared sideways |
| `smile` | curves into a smile |
| `snow` | gathers snow on its letters |
| `soul` | lets its ghost rise out of it |
| `spark` | throws sparks like a firework |
| `spin` | turns around its horizontal axis |
| `split` | is cut in two |
| `spotlight` | is searched by a lamp in the dark |
| `squeeze` | is squeezed |
| `stain` | spreads like ink |
| `stamp` | takes the blow of a rubber stamp |
| `strike` | is crossed out |
| `teeter` | loses the balance and finds it again |
| `threads` | unravels |
| `thunder` | is struck by lightning |
| `tick` | turns in jumps like the hand of a clock |
| `trace` | has a star run along its strokes, which stay lit |
| `trap` | opens like jaws and snaps shut |
| `tremble` | trembles |
| `unchain` | breaks the chain that holds it and is left free |
| `unmirror` | loses its reflection |
| `unroof` | has its upper half torn off by the wind |
| `voice` | vibrates like a sound wave |
| `wave` | waves like a flag |
| `wreck` | pitches like a ship and goes down |

## Changing the lyrics

The words of the script must match `lyrics.txt` and `timing.json`. After changing the words of `lyrics.txt`, and not only their tags, run `lyricly analyze --force`, which repeats the whole analysis, and then either edit the script or replace it with `lyricly script --force`.

To correct the time of a word, edit its `start` and `end`, in seconds, in `timing.json`.
