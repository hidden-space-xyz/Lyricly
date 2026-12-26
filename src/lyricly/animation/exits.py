"""How the words of a verse leave, from the calmest to the most violent.

Each function receives the progress ``s`` of the exit, from 0 to 1, and returns the opacity of the word. The trait
``duration`` is the time that it takes in a normal section, in seconds, and ``sudden`` tells that it clears the place of
the word at once.
"""

import math

from ..easing import ease_out, smoothstep
from .registry import Registry

EXITS = Registry(duration=0.30, sudden=False)


@EXITS.add()
def mist(p, q, s):
    """Dissolve into mist."""
    q["dy"] -= 16 * s * s
    q["blur"] += 10 * s
    return 1 - smoothstep(0.0, 1.0, s)


@EXITS.add(duration=0.44)
def write(p, q, s):
    """Vanish stroke by stroke, in the order in which it would be written."""
    q["write"] = s, q["write"][1]
    return 1 - smoothstep(0.90, 1.0, s)


@EXITS.add(duration=0.46)
def drift(p, q, s):
    """Float away, swaying like smoke."""
    q["dx"] += 16 * s * math.sin(4.0 * s + 6 * p["seed"])
    q["dy"] -= 58 * s**1.6
    q["wave"] += 4.0 * p["unit"] * s
    q["blur"] += 6 * s * s
    return 1 - smoothstep(0.10, 1.0, s)


@EXITS.add(duration=0.52)
def ink(p, q, s):
    """Curl up and fade like ink in water."""
    q["plume"] = max(q["plume"], s)
    q["dy"] += 12 * s * s
    q["blur"] += 2 * s + 6 * s * s
    return 1 - smoothstep(0.15, 1.0, s)


@EXITS.add(duration=0.40)
def water(p, q, s):
    """Sink rippling."""
    q["ripple"] += p["unit"] * 17 * s
    q["dy"] += 30 * s * s
    q["blur"] += 6 * s
    return 1 - smoothstep(0.15, 1.0, s)


@EXITS.add(duration=0.50)
def dust(p, q, s):
    """Turn to dust."""
    q["dust"] = max(q["dust"], s)
    return 1 - smoothstep(0.75, 1.0, s)


@EXITS.add(duration=0.40)
def hollow(p, q, s):
    """Leave only the outline."""
    q["hollow"] = max(q["hollow"], smoothstep(0.0, 0.60, s))
    return 1 - smoothstep(0.45, 1.0, s)


@EXITS.add(duration=0.38)
def threads(p, q, s):
    """Unravel."""
    q["threads"] = max(q["threads"], s)
    return 1 - smoothstep(0.35, 1.0, s)


@EXITS.add()
def fall(p, q, s):
    """Fall out of focus."""
    q["dy"] += 34 * s * s
    q["blur"] += 6 * s
    return 1 - smoothstep(0.0, 1.0, s)


@EXITS.add()
def slide(p, q, s):
    """Slide out, each row towards the opposite side to the one before."""
    q["dx"] -= p["side"] * 110 * s * s
    q["blur_x"] += 14 * s
    return 1 - smoothstep(0.10, 1.0, s)


@EXITS.add(duration=0.34)
def sink(p, q, s):
    """Go down behind its own line."""
    q["cover"] = max(q["cover"], s**1.8)
    return 1 - smoothstep(0.85, 1.0, s)


@EXITS.add(duration=0.34)
def turn(p, q, s):
    """Swing out of view around the vertical axis, each row towards the opposite side to the one before."""
    q["turn"] = "y", -p["side"] * math.pi / 2 * s**1.6
    return 1 - smoothstep(0.75, 1.0, s)


@EXITS.add(duration=0.32)
def roll(p, q, s):
    """Tip out of view around the horizontal axis."""
    q["turn"] = "x", -math.pi / 2 * s**1.6
    q["dy"] -= 18 * s * s
    return 1 - smoothstep(0.75, 1.0, s)


@EXITS.add()
def wind(p, q, s):
    """Leave carried by the wind."""
    q["dx"] += (120 + 90 * p["seed"]) * s**2
    q["dy"] -= 22 * p["seed"] * s**2
    q["blur_x"] += 7 * s
    q["blur"] += 2.5 * s
    q["skew"] -= 0.30 * s
    return (1 - smoothstep(0.0, 1.0, s)) * (1 - smoothstep(0.0, 0.75, s))


@EXITS.add(duration=0.42)
def ash(p, q, s):
    """Burn away."""
    q["burn"] = max(q["burn"], 1.05 * s)
    q["dy"] -= 20 * s * s
    return 1 - smoothstep(0.70, 1.0, s)


@EXITS.add(duration=0.42, sudden=True)
def glass(p, q, s):
    """Break into shards."""
    q["shards"] += 1.8 * ease_out(s)
    return 1 - smoothstep(0.35, 1.0, s)


@EXITS.add(duration=0.28)
def whip(p, q, s):
    """Recoil and be yanked out, each row towards the opposite side to the one before."""
    q["dx"] += p["side"] * (24 * math.sin(math.pi * min(1.0, s / 0.4)) - 620 * s**3)
    q["blur_x"] += 34 * s * s
    q["skew"] += p["side"] * 0.40 * s * s
    return 1 - smoothstep(0.50, 1.0, s)


@EXITS.add(duration=0.36)
def implode(p, q, s):
    """Collapse into a point of light."""
    u = smoothstep(0.12, 1.0, s)
    size = (1 + 0.08 * math.sin(math.pi * min(1.0, s / 0.3))) * (1 - 0.95 * u)
    q["sx"] *= size
    q["sy"] *= size
    q["light"] *= 1 + 3.5 * u
    return 1 - smoothstep(0.85, 1.0, s)


@EXITS.add(duration=0.36)
def erupt(p, q, s):
    """Crouch and shoot upwards."""
    q["dy"] += 14 * math.sin(math.pi * min(1.0, s / 0.35)) - 430 * s**2.6
    q["sy"] *= 1 + 0.30 * s * s
    q["rot"] += (p["seed"] - 0.5) * 22 * s * s
    q["blur"] += 7 * s * s
    return 1 - smoothstep(0.45, 1.0, s)


@EXITS.add(duration=0.62, sudden=True)
def burst(p, q, s):
    """Swell, white-hot, and explode into sparks."""
    swell = smoothstep(0.0, 0.12, s)
    q["sx"] *= 1 + 0.10 * swell
    q["sy"] *= 1 + 0.10 * swell
    q["light"] *= 1 + 2.4 * swell
    q["blast"] = max(0.0, (s - 0.08) / 0.92)
    return 1.0


@EXITS.add(duration=0.70, sudden=True)
def sand(p, q, s):
    """Swell and explode into sand, which the wind takes."""
    swell = smoothstep(0.0, 0.12, s)
    q["sx"] *= 1 + 0.06 * swell
    q["sy"] *= 1 + 0.06 * swell
    q["grit"] = 1.0
    q["blast"] = max(0.0, (s - 0.06) / 0.94)
    return 1.0
