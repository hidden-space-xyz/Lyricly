"""The clock of a word and the movements that several animations share."""

import math

from ..easing import ease_out, mix


class Moment:
    """The instant ``t`` seen from a word, in seconds.

    ``since`` counts from the start of the word, ``row`` from the start of its row and ``after`` from its end. The
    first two run slower the greater the ``pace``, so that an entrance starts earlier and takes longer.
    """

    def __init__(self, t, p, verse, pace=1.0):
        self.t, self.verse = t, verse
        self.since = (t - (verse["start"] if p["effect"] == "early" else p["start"])) / pace
        self.row = (t - verse["rows"][p["line"]]) / pace
        self.after = t - min(p["end"], max(p["start"] + 0.16, verse["leave"] + p["linger"] - 0.62))


def pop_in(q, d, duration, initial, blur=0.0):
    """Scale a word from ``initial`` to its size and return its opacity."""
    u = min(1.0, max(0.0, d / duration))
    e = u * u if initial > 1.3 else ease_out(u)
    q["sx"] *= mix(initial, 1.0, e)
    q["sy"] *= mix(initial, 1.0, e)
    q["blur"] += blur * (1 - e)
    return min(1.0, max(0.0, d / (duration * 0.6)))


def from_dust(q, u):
    """Bring the dust of a word together and return its opacity."""
    u = min(1.0, max(0.0, u))
    q["dust"] = max(q["dust"], 0.92 * (1 - u) ** 1.3)
    return min(1.0, u * 6)


def impact(q, d, strength, s):
    """Shake a word after a blow."""
    if d > 0:
        a = strength * math.exp(-d * 11)
        q["dx"] += a * math.sin(d * 88 + s * 6)
        q["dy"] += a * math.cos(d * 74 + s * 9)
