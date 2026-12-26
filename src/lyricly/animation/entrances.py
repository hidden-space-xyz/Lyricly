"""How the words of a verse enter, from the calmest to the most violent.

Each function returns the opacity of the word. The clock ``now`` already runs at the pace of the section.
"""

import math

from ..easing import ease_out, mix, smoothstep
from ..geometry import CX
from .motion import from_dust, impact, pop_in
from .registry import Registry

ENTRANCES = Registry()


@ENTRANCES.add()
def write(p, q, now):
    """Draw the word stroke by stroke, as if someone were writing it; in a calm song, one word at a time."""
    d = now.t - p["start"] if now.verse["calm"] else now.since
    if p["kind"] == "shout":
        return pop_in(q, d + 0.06, 0.18, 1.18)
    q["write"] = 0.0, min(1.0, max(0.0, (d + 0.07) / min(0.60, max(0.24, 0.95 * (p["end"] - p["start"])))))
    return ease_out((d + 0.07) / 0.05)


@ENTRANCES.add()
def mist(p, q, now):
    """Condense out of the mist."""
    d = now.since
    u = ease_out((d + 0.14) / 0.46)
    q["blur"] += 11 * (1 - u)
    q["dy"] -= 12 * (1 - u)
    return min(1.0, max(0.0, (d + 0.14) / 0.28))


@ENTRANCES.add()
def drift(p, q, now):
    """Float down like a feather."""
    d = now.since
    u = ease_out((d + 0.16) / 0.60)
    sway = math.sin(5.0 * d + 6 * p["seed"]) * (1 - u)
    q["dx"] += 22 * sway
    q["dy"] -= 46 * (1 - u)
    q["rot"] += 6 * sway
    q["blur"] += 4 * (1 - u)
    return min(1.0, max(0.0, (d + 0.16) / 0.28))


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
def water(p, q, now):
    """Settle like a reflection when the water calms down."""
    d = now.since
    u = ease_out((d + 0.15) / 0.62)
    q["ripple"] += 15 * p["unit"] * (1 - u)
    q["blur"] += 5 * (1 - u)
    return min(1.0, max(0.0, (d + 0.15) / 0.26))


@ENTRANCES.add()
def dust(p, q, now):
    """Come together out of dust."""
    return from_dust(q, (now.since + 0.24) / 0.56)


@ENTRANCES.add()
def hollow(p, q, now):
    """Show the outline and fill it up."""
    d = now.since
    q["hollow"] = max(q["hollow"], 1 - smoothstep(0.0, 0.46, d))
    q["blur"] += 3 * (1 - ease_out((d + 0.14) / 0.24))
    return min(1.0, max(0.0, (d + 0.14) / 0.20))


@ENTRANCES.add()
def threads(p, q, now):
    """Weave itself out of loose threads."""
    d = now.since
    q["threads"] = max(q["threads"], 1 - ease_out((d + 0.14) / 0.52))
    return min(1.0, max(0.0, (d + 0.14) / 0.16))


@ENTRANCES.add()
def pop(p, q, now):
    """Swell into place."""
    return pop_in(q, now.since + 0.06, 0.17, 0.90)


@ENTRANCES.add()
def slide(p, q, now):
    """Slide in, each row from the opposite side to the one before."""
    d = now.since
    u = ease_out((d + 0.10) / 0.30)
    q["dx"] += p["side"] * 78 * (1 - u)
    q["blur_x"] += 13 * (1 - u)
    return min(1.0, max(0.0, (d + 0.10) / 0.16))


@ENTRANCES.add()
def rise(p, q, now):
    """Come up from behind its own line."""
    d = now.since
    q["cover"] = max(q["cover"], 1 - ease_out((d + 0.10) / 0.40))
    return min(1.0, max(0.0, (d + 0.10) / 0.04))


@ENTRANCES.add()
def turn(p, q, now):
    """Swing into view around the vertical axis, each row from the opposite side to the one before."""
    d = now.since
    u = ease_out((d + 0.11) / 0.42)
    if u < 1:
        q["turn"] = "y", p["side"] * math.pi / 2 * (1 - u)
    return min(1.0, max(0.0, (d + 0.11) / 0.08))


@ENTRANCES.add()
def roll(p, q, now):
    """Tip up into view around the horizontal axis."""
    d = now.since
    u = ease_out((d + 0.10) / 0.36)
    if u < 1:
        q["turn"] = "x", math.pi / 2 * (1 - u)
    q["dy"] += 18 * (1 - u)
    return min(1.0, max(0.0, (d + 0.10) / 0.08))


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
def whip(p, q, now):
    """Shoot in from one side, overshoot and spring back, each row from the opposite side to the one before."""
    d, side = now.since, p["side"]
    u = min(1.0, max(0.0, (d + 0.08) / 0.13))
    spring = max(d - 0.05, 0.0)
    q["dx"] += side * (520 * (1 - u) ** 2 - 26 * math.exp(-spring * 13) * math.sin(spring * 34))
    q["sx"] *= 1 + 0.45 * (1 - u)
    q["blur_x"] += 38 * (1 - u)
    q["skew"] -= side * 0.34 * (1 - u)
    return min(1.0, max(0.0, (d + 0.08) / 0.06))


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


@ENTRANCES.add()
def glass(p, q, now):
    """Snap together out of shards."""
    d = now.since
    u = min(1.0, max(0.0, (d + 0.12) / 0.19))
    q["shards"] += 2.0 * (1 - u) ** 1.6
    q["light"] *= 1 + 1.2 * math.exp(-max(d - 0.05, 0.0) * 12) * u
    impact(q, d - 0.07, 3.0, p["seed"])
    return min(1.0, max(0.0, (d + 0.12) / 0.07))


@ENTRANCES.add()
def ash(p, q, now):
    """Catch fire backwards, from the embers to the whole word."""
    d = now.since
    q["burn"] = max(q["burn"], 1.05 * (1 - min(1.0, max(0.0, (d + 0.11) / 0.27))))
    return min(1.0, max(0.0, (d + 0.11) / 0.05))


@ENTRANCES.add()
def flash(p, q, now):
    """Appear whole and white-hot, and cool down."""
    d = now.since + 0.04
    heat = math.exp(-max(d, 0.0) * 9)
    q["light"] *= 1 + 4.0 * heat
    q["sx"] *= 1 + 0.10 * heat
    q["sy"] *= 1 + 0.10 * heat
    impact(q, d, 3.0, p["seed"])
    return min(1.0, max(0.0, d / 0.04))


@ENTRANCES.add()
def quake(p, q, now):
    """Appear whole, shaking violently until it settles."""
    d, s = now.since + 0.05, p["seed"]
    a = math.exp(-max(d, 0.0) * 6.5)
    q["dx"] += 15 * a * math.sin(d * 97 + s * 6)
    q["dy"] += 10 * a * math.cos(d * 83 + s * 9)
    q["rot"] += 3.5 * a * math.sin(d * 71 + s * 4)
    if a > 0.08:
        q["echoes"] += [(26 * a, 0, 0.35 * a), (-26 * a, 0, 0.35 * a)]
    return min(1.0, max(0.0, d / 0.05))
