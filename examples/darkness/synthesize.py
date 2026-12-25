"""Synthesize the instrumental of the example, so that no recording has to be distributed.

Writes ``input/song.wav``: slow minor chords, bell notes before and after the words, and
drums in the intense part. It has no voice; the timing of the words comes from ``timing.json``.
"""

from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 44100
DURATION = 56.0
BEAT = 60 / 80
CHORDS = ((57, 60, 64), (53, 57, 60), (55, 59, 62), (52, 56, 59))
BELLS = (1.0, 2.6, 4.4, 6.1, 7.7, 9.3, 45.9, 47.7, 49.4, 51.2)
LEVELS = ((0, 0.25), (10, 0.30), (18, 0.45), (25, 0.85), (32, 1.0), (40, 1.0), (43, 0.30), (56, 0.20))
DRUMS = (25.5, 41.0)


def frequency(note):
    return 440 * 2 ** ((note - 69) / 12)


def add(track, start, sound):
    first = int(start * RATE)
    stop = min(len(track), first + len(sound))
    track[first:stop] += sound[: stop - first]


def main():
    t = np.arange(int(DURATION * RATE)) / RATE
    track = np.zeros_like(t)
    bar = 4 * BEAT
    for k in range(int(DURATION / bar) + 1):
        u = np.arange(int((bar + 1.5) * RATE)) / RATE
        shape = np.clip(u / 0.8, 0, 1) * np.clip((bar + 1.5 - u) / 1.5, 0, 1)
        chord = CHORDS[k % len(CHORDS)]
        for note in (*chord, chord[0] - 12, chord[0] - 24):
            for detune in (-0.6, 0.0, 0.7):
                add(track, k * bar, 0.035 * shape * np.sin(2 * np.pi * (frequency(note) + detune) * u))
    track *= np.interp(t, *zip(*LEVELS))
    u = np.arange(3 * RATE) / RATE
    for k, start in enumerate(BELLS):
        tone = frequency(CHORDS[k % len(CHORDS)][k % 3] + 12)
        add(track, start, 0.16 * np.exp(-1.6 * u) * (np.sin(2 * np.pi * tone * u) + 0.4 * np.sin(4.02 * np.pi * tone * u)))
    u = np.arange(int(0.35 * RATE)) / RATE
    kick = 0.7 * np.exp(-11 * u) * np.sin(2 * np.pi * (48 * u + 5.5 * (1 - np.exp(-28 * u))))
    snare = 0.28 * np.exp(-16 * u) * np.random.default_rng(5).standard_normal(len(u))
    for k, start in enumerate(np.arange(DRUMS[0], DRUMS[1], BEAT)):
        add(track, start, snare if k % 2 else kick)
    track *= np.clip((DURATION - t) / 5, 0, 1)
    samples = 0.8 * track / np.abs(track).max()
    sf.write(str(Path(__file__).parent / "input" / "song.wav"), np.stack((samples, samples), 1), RATE, subtype="PCM_16")


if __name__ == "__main__":
    main()
