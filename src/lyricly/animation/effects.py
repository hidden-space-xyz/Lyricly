"""What the tags of the lyrics do to their words, in alphabetical order.

The trait ``entrance`` replaces the entrance of the verse with another one for the word.
"""

import math

from ..easing import ease_out, mix, smoothstep
from .motion import impact
from .registry import Registry

EFFECTS = Registry(entrance=None)


@EFFECTS.add()
def approach(p, q, now):
    """Grow from far away."""
    u = ease_out((now.since + 0.05) / 0.40)
    q["sx"] *= mix(0.30, 1.0, u)
    q["sy"] *= mix(0.30, 1.0, u)
    q["blur"] += 2.5 * (1 - u)


@EFFECTS.add()
def bars(p, q, now):
    """Lock the word behind bars."""
    q["bars"] = ease_out((now.after + 0.10) / 0.38)


@EFFECTS.add()
def bend(p, q, now):
    """Bend down under the weight."""
    u = ease_out((now.since - 0.1) / 0.7)
    q["rot"] += 9 * u + 1.2 * math.sin(now.since * 9) * math.exp(-now.since * 1.6)
    q["dy"] += 17 * u


@EFFECTS.add()
def blackout(p, q, now):
    """Dim the word while the scene darkens everything else."""
    q["alpha"] *= 1 - 0.55 * smoothstep(0.25, 0.60, now.after)


@EFFECTS.add()
def burn(p, q, now):
    """Burn away."""
    q["burn"] = smoothstep(-0.05, 0.85, now.after)


@EFFECTS.add()
def claw(p, q, now):
    """Tear the word with three claw marks."""
    q["claw"] = min(1.0, max(0.0, (now.after + 0.14) / 0.22))
    q["wound"] = math.exp(-max(now.after, 0.0) * 2.0)
    impact(q, now.after + 0.08, 5.0, p["seed"])


@EFFECTS.add()
def clear(p, q, now):
    """Come into focus."""
    q["blur"] += 15 * (1 - ease_out((now.since + 0.05) / 1.0))


@EFFECTS.add()
def coin(p, q, now):
    """Spin like a tossed coin."""
    q["turn"] = ("x", 6 * math.pi * ease_out((now.after + 0.12) / 0.95))


@EFFECTS.add()
def crack(p, q, now):
    """Crack without breaking."""
    q["crack"] = ease_out((now.after + 0.08) / 0.40)


@EFFECTS.add()
def dazzle(p, q, now):
    """Go out of focus."""
    q["blur"] += 11 * smoothstep(-0.25, 0.75, now.after)


@EFFECTS.add()
def double(p, q, now):
    """Split into two ghosts."""
    u = smoothstep(0.0, 0.35, now.since) * (1 - 0.6 * smoothstep(0.9, 2.0, now.after))
    b = p["unit"] * (13 + 6 * math.sin(now.t * 2.3))
    q["echoes"] += [(b * u, 5 * u, 0.42), (-b * u, -4 * u, 0.42)]
    q["alpha"] *= 1 - 0.35 * u


@EFFECTS.add()
def drip(p, q, now):
    """Melt and drip."""
    q["drip"] = smoothstep(-0.1, 1.5, now.after)


@EFFECTS.add()
def drop(p, q, now):
    """Fall heavily into place."""
    u = min(max(now.since + 0.05, 0) / 0.17, 1.0)
    q["dy"] += -95 * (1 - u * u)
    hit = max(0.0, now.since - 0.12)
    if hit > 0:
        q["dy"] += 13 * (1 - math.exp(-hit * 14)) + 7 * math.exp(-hit * 9) * math.sin(hit * 42)
        q["rot"] += 2.6 * (1 - math.exp(-hit * 9))


@EFFECTS.add()
def dust(p, q, now):
    """Turn to dust."""
    q["dust"] = min(1.0, max(0.0, (now.after + 0.02) / 1.15))


@EFFECTS.add()
def early(p, q, now):
    """Appear with the first word of the verse, as ``Moment`` counts its time from there."""


@EFFECTS.add()
def echo(p, q, now):
    """Repeat upwards."""
    u = ease_out(now.since / 0.8)
    q["echoes"] += [(0, -44 * u, 0.34), (0, -84 * u, 0.17), (0, -120 * u, 0.08)]


@EFFECTS.add()
def ember(p, q, now):
    """Glow like an ember."""
    q["ember"] = smoothstep(-0.10, 0.50, now.after)


@EFFECTS.add()
def engrave(p, q, now):
    """Fill up from the outline."""
    q["hollow"] = 1 - smoothstep(0.02, 0.32, now.since)


@EFFECTS.add()
def evaporate(p, q, now):
    """Evaporate."""
    u = smoothstep(0.05, 0.95, now.after)
    q["blur"] += 15 * u
    q["alpha"] *= 1 - 0.93 * u
    q["dy"] -= 26 * u
    q["sx"] *= 1 + 0.10 * u


@EFFECTS.add()
def fall(p, q, now):
    """Fall out of the verse."""
    u = max(0.0, now.after - 0.02)
    q["dy"] += 620 * u * u
    q["rot"] += 34 * u


@EFFECTS.add()
def flicker(p, q, now):
    """Flicker like a failing light."""
    n = math.sin(now.t * 9.1 + p["seed"]) + math.sin(now.t * 14.3)
    q["alpha"] *= mix(1.0, 0.12 if n < -0.35 else 0.95, smoothstep(0.0, 0.25, now.after + 0.25))


@EFFECTS.add()
def flip(p, q, now):
    """Turn around the vertical axis."""
    q["turn"] = ("y", 2 * math.pi * smoothstep(-0.08, 0.72, now.after))


@EFFECTS.add()
def focus(p, q, now):
    """Stay sharp while ``Lyrics`` blurs the other words of the verse."""


@EFFECTS.add()
def freeze(p, q, now):
    """Freeze over."""
    q["freeze"] = smoothstep(-0.25, 0.55, now.after)


def form_from_dust(p, q, now):
    """Enter as dust that comes together."""
    u = min(1.0, max(0.0, (now.since + 0.55) / 0.75))
    q["dust"] = 0.92 * (1 - u) ** 1.3
    return min(1.0, u * 6)


@EFFECTS.add(entrance=form_from_dust)
def gather(p, q, now):
    """Form out of dust, instead of entering like the verse."""


@EFFECTS.add()
def grow(p, q, now):
    """Grow slightly."""
    u = ease_out((now.after + 0.20) / 0.6)
    growth = min(0.11, 24 / p["width"])
    q["sx"] *= 1 + growth * u
    q["sy"] *= 1 + growth * u


@EFFECTS.add()
def heartbeat(p, q, now):
    """Beat."""
    d = max(now.since, 0.0) % 0.80
    u = (math.exp(-(((d - 0.09) / 0.055) ** 2)) + 0.62 * math.exp(-(((d - 0.29) / 0.065) ** 2))) * smoothstep(0.0, 0.1, now.since)
    q["sx"] *= 1 + 0.11 * u
    q["sy"] *= 1 + 0.11 * u
    q["light"] *= 1 + 0.40 * u


@EFFECTS.add()
def hide(p, q, now):
    """Hide below the line."""
    q["hide"] = smoothstep(0.0, 0.55, now.after)


@EFFECTS.add()
def hollow(p, q, now):
    """Leave only the outline."""
    q["hollow"] = smoothstep(-0.02, 0.70, now.after)


@EFFECTS.add()
def lift(p, q, now):
    """Rise like a cloth in the wind."""
    u = ease_out((now.after + 0.1) / 0.7)
    q["dy"] -= 20 * u
    q["rot"] -= 4.0 * u
    q["wave"] = 5.0 * p["unit"] * u * (0.35 + 0.65 * math.exp(-max(now.after, 0) * 1.4))


@EFFECTS.add()
def open_(p, q, now):
    """Open like a door."""
    q["open"] = 1.02 * smoothstep(0.02, 0.60, now.after)


@EFFECTS.add()
def push(p, q, now):
    """Push aside all the words of the verse that have this tag, when the last one ends."""
    u = smoothstep(0.02, 0.6, now.t - max(word["end"] for word in now.verse["words"] if word["effect"] == "push"))
    q["dx"] += 62 * u
    q["rot"] += 2.0 * u


@EFFECTS.add()
def recede(p, q, now):
    """Move away."""
    u = smoothstep(0.0, 0.75, now.after)
    q["sx"] *= mix(1.0, 0.36, u)
    q["sy"] *= mix(1.0, 0.36, u)
    q["dy"] -= 22 * u
    q["blur"] += 2.0 * u
    q["alpha"] *= 1 - 0.55 * u


@EFFECTS.add()
def resist(p, q, now):
    """Start to unravel and recover."""
    q["threads"] = 0.62 * smoothstep(0.0, 0.32, now.after) * (1 - smoothstep(0.42, 0.66, now.after))


@EFFECTS.add()
def ripple(p, q, now):
    """Ripple like water."""
    q["ripple"] += 4.2 * p["unit"] * smoothstep(-0.15, 0.45, now.since)


@EFFECTS.add()
def shatter(p, q, now):
    """Break into pieces."""
    q["shards"] = 0.30 * ease_out((now.after + 0.05) / 0.16) + 1.55 * max(0.0, now.after - 0.24) ** 1.15
    q["alpha"] *= 1 - smoothstep(0.62, 1.25, now.after)


@EFFECTS.add()
def shine(p, q, now):
    """Cross the word with a gleam."""
    u = (now.after + 0.12) / 0.80
    q["shine"] = -0.35 + 1.75 * min(max(u, 0.0), 1.0) if u > 0 else None


@EFFECTS.add()
def shrink(p, q, now):
    """Shrink, trembling."""
    u = ease_out((now.after + 0.05) / 0.45)
    q["sx"] *= 1 - 0.36 * u
    q["sy"] *= 1 - 0.36 * u
    q["dx"] += 1.5 * u * math.sin(now.t * 61)


@EFFECTS.add()
def sink(p, q, now):
    """Sink."""
    u = smoothstep(0.05, 1.0, now.after + 0.2)
    q["dy"] += 58 * u
    q["rot"] += 5 * u
    q["alpha"] *= 1 - 0.12 * u


@EFFECTS.add()
def smear(p, q, now):
    """Smear sideways."""
    q["smear"] = smoothstep(-0.05, 0.60, now.after)


@EFFECTS.add()
def spin(p, q, now):
    """Turn around the horizontal axis."""
    q["turn"] = ("x", 2 * math.pi * smoothstep(-0.14, 0.36, now.after))


@EFFECTS.add()
def split(p, q, now):
    """Cut the word in two."""
    q["cut"] = 12 * p["unit"] * ease_out((now.after + 0.05) / 0.3)


@EFFECTS.add()
def squeeze(p, q, now):
    """Squeeze the word."""
    u = ease_out((now.after + 0.15) / 0.3)
    q["sx"] *= 1 - 0.26 * u
    q["sy"] *= 1 + 0.07 * u
    q["dx"] += 2.2 * u * math.sin(now.t * 66)


@EFFECTS.add()
def stain(p, q, now):
    """Spread like ink."""
    q["stain"] = smoothstep(-0.05, 0.75, now.after)


@EFFECTS.add()
def strike(p, q, now):
    """Cross out the word."""
    q["strike"] = ease_out((now.after + 0.04) / 0.34)


@EFFECTS.add()
def threads(p, q, now):
    """Unravel."""
    q["threads"] = 0.80 * smoothstep(0.0, 1.0, now.after)


@EFFECTS.add()
def tremble(p, q, now):
    """Tremble."""
    s = p["seed"]
    a = (1.0 if now.verse["intense"] else 0.6) * mix(1.0, 0.45, smoothstep(0.3, 1.4, now.after))
    q["dx"] += a * 4 * math.sin(now.t * 47 + s * 9)
    q["dy"] += a * 3 * math.sin(now.t * 59 + s * 5)
    q["rot"] += a * 1.6 * math.sin(now.t * 47 + s)


@EFFECTS.add()
def unmirror(p, q, now):
    """Lose the reflection."""
    q["mirror_alpha"] *= 1 - 0.97 * smoothstep(0.3, 1.5, now.after)


@EFFECTS.add()
def wave(p, q, now):
    """Wave like a flag."""
    q["wave"] = 4.2 * p["unit"] * smoothstep(0.0, 0.40, now.since)
