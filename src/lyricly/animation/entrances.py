"""How the words of a verse enter. Each function returns the opacity of the word."""

import math

from ..easing import ease_out, mix, smoothstep
from ..geometry import CX
from .motion import impact, pop_in
from .registry import Registry

ENTRANCES = Registry()


@ENTRANCES.add()
def write(p, q, now):
    """Write the word from left to right."""
    d = now.since
    if p["kind"] == "shout":
        return pop_in(q, d + 0.06, 0.18, 1.18)
    q["write"] = (d + 0.07) / min(0.52, max(0.16, 0.85 * (p["end"] - p["start"])))
    return ease_out((d + 0.07) / 0.10)


@ENTRANCES.add()
def mist(p, q, now):
    """Condense out of the mist."""
    d = now.since
    u = ease_out((d + 0.14) / 0.46)
    q["blur"] += 11 * (1 - u)
    q["dy"] -= 12 * (1 - u)
    return min(1.0, max(0.0, (d + 0.14) / 0.28))


@ENTRANCES.add()
def phrase(p, q, now):
    """Bring in the whole row at once and light each word when it is sung."""
    u = ease_out((now.row + 0.12) / 0.40)
    q["blur"] += 5 * (1 - u)
    q["light"] *= mix(0.50, 1.0, smoothstep(-0.06, 0.12, now.since))
    return u


@ENTRANCES.add()
def emerge(p, q, now):
    """Rise from below."""
    d = now.since
    u = ease_out((d + 0.16) / 0.50)
    q["dy"] += (62 - 16 * p["line"]) * (1 - u)
    q["blur"] += 3 * (1 - u)
    return min(1.0, max(0.0, (d + 0.16) / 0.22))


@ENTRANCES.add()
def pop(p, q, now):
    """Swell into place."""
    return pop_in(q, now.since + 0.06, 0.17, 0.90)


@ENTRANCES.add()
def slide(p, q, now):
    """Slide in, each row from the opposite side to the one before."""
    d = now.since
    side = -1 if sorted(now.verse["rows"]).index(p["line"]) % 2 == 0 else 1
    u = ease_out((d + 0.10) / 0.30)
    q["dx"] += side * 78 * (1 - u)
    q["blur_x"] += 13 * (1 - u)
    return min(1.0, max(0.0, (d + 0.10) / 0.16))


@ENTRANCES.add()
def slam(p, q, now):
    """Hit the picture from the front."""
    d, s = now.since, p["seed"]
    q["rot"] += (s - 0.5) * 9 * (1 - ease_out((d + 0.05) / 0.12))
    impact(q, d - 0.05, 4.0, s)
    return pop_in(q, d + 0.05, 0.11, 1.85, 5.0)


@ENTRANCES.add()
def charge(p, q, now):
    """Hit the picture row by row and light each word when it is sung."""
    d = now.row
    q["light"] *= mix(0.58, 1.0, smoothstep(-0.05, 0.07, now.since))
    e = 1 - min(1.0, max(0.0, (d + 0.06) / 0.13)) ** 2
    q["dx"] += (p["cx"] - CX) * 0.55 * e
    impact(q, d - 0.07, 5.0, 0.3 + 0.4 * p["line"])
    return pop_in(q, d + 0.06, 0.13, 1.55, 6.0)


@ENTRANCES.add()
def gust(p, q, now):
    """Arrive carried by the wind."""
    d = now.since
    u = ease_out((d + 0.09) / 0.24)
    q["dx"] -= 230 * (1 - u)
    q["dy"] += (p["seed"] - 0.5) * 46 * (1 - u)
    q["blur_x"] += 30 * (1 - u)
    q["skew"] += 0.42 * (1 - u) - 0.16 * math.exp(-max(d - 0.10, 0) * 7) * math.sin(max(d - 0.10, 0) * 21)
    return min(1.0, max(0.0, (d + 0.09) / 0.11))


@ENTRANCES.add()
def erupt(p, q, now):
    """Shoot up from below and overshoot."""
    d, s = now.since, p["seed"]
    u = min(1.0, max(0.0, (d + 0.07) / 0.17))
    q["dy"] += 190 * (1 - u) ** 2 - 16 * math.sin(math.pi * min(1.0, max(0.0, (d - 0.07) / 0.20)))
    q["rot"] += (s - 0.5) * 16 * (1 - u)
    q["blur"] += 6 * (1 - u)
    impact(q, d - 0.10, 4.0, s)
    return min(1.0, max(0.0, (d + 0.07) / 0.09))
