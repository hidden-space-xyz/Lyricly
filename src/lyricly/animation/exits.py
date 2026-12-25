"""How the words of a verse leave.

Each function receives the progress ``s`` of the exit, from 0 to 1, and returns the opacity of the word. The trait
``duration`` is the time that it takes, in seconds.
"""

from ..easing import ease_out, smoothstep
from .registry import Registry

EXITS = Registry(duration=0.30)


@EXITS.add()
def mist(p, q, s):
    """Dissolve into mist."""
    q["dy"] -= 16 * s * s
    q["blur"] += 10 * s
    return 1 - smoothstep(0.0, 1.0, s)


@EXITS.add()
def wind(p, q, s):
    """Leave carried by the wind."""
    q["dx"] += (120 + 90 * p["seed"]) * s**2
    q["dy"] -= 22 * p["seed"] * s**2
    q["blur_x"] += 7 * s
    q["blur"] += 2.5 * s
    q["skew"] -= 0.30 * s
    return (1 - smoothstep(0.0, 1.0, s)) * (1 - smoothstep(0.0, 0.75, s))


@EXITS.add()
def fall(p, q, s):
    """Fall out of focus."""
    q["dy"] += 34 * s * s
    q["blur"] += 6 * s
    return 1 - smoothstep(0.0, 1.0, s)


@EXITS.add(duration=0.50)
def dust(p, q, s):
    """Turn to dust."""
    q["dust"] = max(q["dust"], s)
    return 1 - smoothstep(0.75, 1.0, s)


@EXITS.add(duration=0.42)
def ash(p, q, s):
    """Burn away."""
    q["burn"] = max(q["burn"], 1.05 * s)
    q["dy"] -= 20 * s * s
    return 1 - smoothstep(0.70, 1.0, s)


@EXITS.add(duration=0.42)
def glass(p, q, s):
    """Break into shards."""
    q["shards"] += 1.8 * ease_out(s)
    return 1 - smoothstep(0.35, 1.0, s)


@EXITS.add(duration=0.38)
def threads(p, q, s):
    """Unravel."""
    q["threads"] = max(q["threads"], s)
    return 1 - smoothstep(0.35, 1.0, s)


@EXITS.add(duration=0.40)
def water(p, q, s):
    """Sink rippling."""
    q["ripple"] += p["unit"] * 17 * s
    q["dy"] += 30 * s * s
    q["blur"] += 6 * s
    return 1 - smoothstep(0.15, 1.0, s)


@EXITS.add(duration=0.40)
def hollow(p, q, s):
    """Leave only the outline."""
    q["hollow"] = max(q["hollow"], smoothstep(0.0, 0.60, s))
    return 1 - smoothstep(0.45, 1.0, s)
