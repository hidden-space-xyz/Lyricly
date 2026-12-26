"""The drums and the voice of the song as curves with ``TICKS`` samples per second."""

import numpy as np

from ..geometry import TICKS


def level_hits(hits, smallest):
    """Even out drum hits against their neighbours and drop the weak ones."""
    output = []
    for t0, f0 in hits:
        near = hits[np.abs(hits[:, 0] - t0) < 6, 1]
        f = (f0 / np.percentile(near, 85)) ** 0.7
        if f > smallest:
            output.append((t0, min(f, 1.25)))
    return np.array(output).reshape(-1, 2)


def envelope(hits, n, decay):
    """Turn hits into a curve that jumps and decays."""
    y = np.zeros(n)
    for t0, f0 in hits:
        k = np.arange(int(t0 * TICKS), min(n, int((t0 + 2.0) * TICKS)))
        d = np.maximum(k / TICKS - t0, 0)
        y[k] = np.maximum(y[k], f0 * np.exp(-d / decay) * (1 - np.exp(-d / 0.045)) * 1.45)
    return y


class Rhythm:
    """What the picture feels of the music: ``kick``, ``snare``, ``vocals`` and ``jolt``, the sharp part of both drums."""

    def __init__(self, features, n):
        kick, snare = level_hits(features["kick"], 0.55), level_hits(features["snare"], 0.60)
        self.kick, self.snare = envelope(kick, n, 0.30), envelope(snare, n, 0.22)
        self.jolt = np.maximum(envelope(kick, n, 0.20), 0.6 * envelope(snare, n, 0.16))
        vocals = features["vocals"]
        self.vocals = np.pad(vocals, (0, max(0, n - len(vocals))), mode="edge")

    def strongest(self, t, reach):
        """Moment of the hardest drum hit within ``reach`` seconds of ``t``, or ``t`` itself when there is none."""
        first = max(0, round((t - reach) * TICKS))
        around = self.jolt[first : round((t + reach) * TICKS) + 1]
        return (first + int(np.argmax(around))) / TICKS - 0.05 if len(around) and around.max() > 0.2 else t
