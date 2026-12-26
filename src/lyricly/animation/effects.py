"""What the tags of the lyrics do to their words, in alphabetical order.

The trait ``entrance`` replaces the entrance of the verse with another one for the word, always at the same pace.
``linger`` is how many seconds the word can stay after its verse, if the next one does not need its place, and
``blow`` when it shakes the rest of the verse, in seconds after its end.
"""

import math

from ..easing import ease_out, mix, smoothstep
from .motion import from_dust, impact
from .registry import Registry

EFFECTS = Registry(entrance=None, linger=0.0, blow=None)


@EFFECTS.add()
def alarm(p, q, now):
    """Turn red under the beam of a siren."""
    q["alarm"] = smoothstep(-0.10, 0.12, now.since) * mix(1.0, 0.45, smoothstep(0.8, 1.8, now.after))


@EFFECTS.add(linger=0.2)
def align(p, q, now):
    """Start as a double image and line up."""
    off = 1 - smoothstep(0.05, 0.75, now.since)
    x, y = 0.55 * p["x_height"] * off, 0.20 * p["x_height"] * off * math.cos(now.since * 9)
    if off:
        q["echoes"] += [(x, -y, 0.60 * off**0.5, 1.0, 0.6), (-x, y, 0.60 * off**0.5, 1.0, 0.6)]
    q["alpha"] *= 1 - 0.45 * off
    q["light"] *= 1 + 0.80 * math.exp(-(((now.since - 0.78) / 0.10) ** 2))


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


@EFFECTS.add(linger=0.35)
def blink(p, q, now):
    """Close and open like eyes."""
    shut = max(math.exp(-(((now.after - at) / 0.055) ** 2)) for at in (0.10, 0.44))
    q["sy"] *= 1 - 0.93 * shut
    q["light"] *= 1 + 0.45 * smoothstep(0.44, 0.56, now.after) * math.exp(-max(now.after - 0.56, 0) * 3)


@EFFECTS.add()
def breathe(p, q, now):
    """Breathe slowly and leave the breath in the cold air."""
    u, phase = smoothstep(0.0, 0.5, now.since), now.since / 1.9
    lungs = 0.5 - 0.5 * math.cos(2 * math.pi * phase)
    q["sx"] *= 1 + 0.050 * u * lungs
    q["sy"] *= 1 + 0.085 * u * lungs
    out = max(0.0, phase % 1 - 0.5) * 2
    if out:
        k = p["unit"]
        q["echoes"] += [((10 + 34 * out) * k, -(8 + 30 * out) * k, 0.34 * u * math.sin(math.pi * out), 1.0 + 0.16 * out, 4 + 13 * out)]


@EFFECTS.add(linger=0.5)
def brim(p, q, now):
    """Fill up until it spills over."""
    q["hollow"] = 1 - smoothstep(-0.25, 0.35, now.after)
    u = smoothstep(0.30, 0.70, now.after)
    q["sx"] *= 1 + 0.045 * u
    q["sy"] *= 1 + 0.075 * u
    q["drip"] = 0.75 * smoothstep(0.38, 1.15, now.after)


def appear(p, q, now):
    """Enter at once, when the word starts."""
    return float(now.since > -0.12)


@EFFECTS.add(entrance=appear, linger=0.3)
def build(p, q, now):
    """Rise floor by floor, instead of entering like the verse."""
    q["floors"] = min(1.0, max(0.0, (now.since + 0.12) / 0.80))


@EFFECTS.add()
def burn(p, q, now):
    """Burn away."""
    q["burn"] = smoothstep(-0.05, 0.85, now.after)


@EFFECTS.add(linger=0.4)
def bury(p, q, now):
    """Sink into the snow."""
    u = smoothstep(-0.15, 0.75, now.after)
    q["bury"] = u
    q["dy"] += 0.20 * p["x_height"] * u
    q["rot"] += 2.5 * u


@EFFECTS.add()
def calm(p, q, now):
    """Come to rest until nothing moves."""
    u = math.exp(-max(now.since, 0.0) * 2.4)
    q["ripple"] += 8.0 * p["unit"] * u
    q["rot"] += 2.2 * u * math.sin(now.since * 5)
    q["light"] *= 1 + 0.22 * smoothstep(0.5, 1.4, now.since)


@EFFECTS.add()
def candle(p, q, now):
    """Glow by the light of a candle."""
    q["candle"] = smoothstep(-0.20, 0.55, now.since)


@EFFECTS.add(linger=0.3)
def chain(p, q, now):
    """Close a chain over the word."""
    q["chain"] = ease_out((now.after + 0.22) / 0.42), 0.0
    impact(q, now.after - 0.12, 3.5, p["seed"])


@EFFECTS.add(linger=0.4)
def circle(p, q, now):
    """Circle the word with a red pen."""
    q["circle"] = smoothstep(-0.10, 0.52, now.after) * 1.02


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


@EFFECTS.add(linger=0.3)
def climb(p, q, now):
    """Climb three steps."""
    for step in range(3):
        u = ease_out((now.after + 0.12 - 0.19 * step) / 0.15)
        q["dy"] -= 0.15 * p["x_height"] * u
        q["dx"] += 0.07 * p["x_height"] * u


@EFFECTS.add()
def coin(p, q, now):
    """Spin like a tossed coin."""
    q["turn"] = ("x", 6 * math.pi * ease_out((now.after + 0.12) / 0.95))


@EFFECTS.add()
def crack(p, q, now):
    """Crack without breaking."""
    q["crack"] = ease_out((now.after + 0.08) / 0.40)


@EFFECTS.add(linger=0.4, blow=0.04)
def crush(p, q, now):
    """Be flattened under a weight."""
    hit, press = min(max((now.after + 0.06) / 0.10, 0.0), 1.0) ** 2, smoothstep(0.30, 0.95, now.after)
    flat = 0.32 * hit + 0.16 * press
    q["sy"] *= 1 - flat
    q["sx"] *= 1 + 0.07 * hit + 0.04 * press
    q["dy"] += p["pivot"] * flat
    q["dx"] += 1.4 * press * math.sin(now.t * 67)
    impact(q, now.after - 0.04, 5.0, p["seed"])


@EFFECTS.add(linger=0.4)
def dawn(p, q, now):
    """Have the sun rise behind it."""
    q["dawn"] = smoothstep(-0.20, 0.90, now.since)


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
def drive(p, q, now):
    """Drive in and brake."""
    u = ease_out((now.since + 0.16) / 0.46)
    q["dx"] -= 420 * (1 - u)
    q["blur_x"] += 34 * (1 - u)
    stop = max(0.0, now.since - 0.20)
    q["skew"] += 0.20 * (1 - u) - 0.16 * math.exp(-stop * 7) * math.sin(stop * 17)


@EFFECTS.add()
def drop(p, q, now):
    """Fall heavily into place."""
    u = min(max(now.since + 0.05, 0) / 0.17, 1.0)
    q["dy"] += -95 * (1 - u * u)
    hit = max(0.0, now.since - 0.12)
    if hit > 0:
        q["dy"] += 13 * (1 - math.exp(-hit * 14)) + 7 * math.exp(-hit * 9) * math.sin(hit * 42)
        q["rot"] += 2.6 * (1 - math.exp(-hit * 9))


@EFFECTS.add(linger=0.6)
def drown(p, q, now):
    """Go under the water."""
    u = smoothstep(-0.25, 0.80, now.after)
    q["flood"] = u
    q["dy"] += 0.20 * p["x_height"] * u + 1.5 * math.sin(now.t * 3.1)
    q["rot"] += 2.0 * math.sin(now.t * 2.2) * u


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


@EFFECTS.add(linger=0.35)
def elude(p, q, now):
    """Slip away twice."""
    for at in (0.0, 0.30):
        u = ease_out((now.after + 0.06 - at) / 0.24)
        q["dx"] += 0.46 * p["x_height"] * u
        q["dy"] -= 0.16 * p["x_height"] * u
        q["blur_x"] += 12 * p["unit"] * u * (1 - u)


@EFFECTS.add()
def ember(p, q, now):
    """Glow like an ember."""
    q["ember"] = smoothstep(-0.10, 0.50, now.after)


@EFFECTS.add(linger=0.8)
def endless(p, q, now):
    """Drift away while a light runs along its strokes again and again."""
    d = max(now.since - 0.15, 0.0)
    q["trace"] = 1.30 * (d / 0.90 % 1), 1.4 * smoothstep(0.0, 0.25, d)
    size = 1 - 0.13 * smoothstep(0.0, 2.6, d)
    q["sx"] *= size
    q["sy"] *= size


@EFFECTS.add()
def engrave(p, q, now):
    """Fill up from the outline."""
    q["hollow"] = 1 - smoothstep(0.02, 0.32, now.since)


@EFFECTS.add(linger=0.5)
def engulf(p, q, now):
    """Sink into the sand."""
    u = smoothstep(-0.20, 0.95, now.after)
    q["bury"], q["grit"] = u, 1.0
    q["dy"] += 0.34 * p["x_height"] * u
    q["rot"] += 3.0 * u


@EFFECTS.add(linger=0.4)
def erode(p, q, now):
    """Be worn away by the wind, which leaves only a part."""
    q["dust"] = 0.46 * smoothstep(-0.10, 1.10, now.after)


@EFFECTS.add()
def evaporate(p, q, now):
    """Evaporate."""
    u = smoothstep(0.05, 0.95, now.after)
    q["blur"] += 15 * u
    q["alpha"] *= 1 - 0.93 * u
    q["dy"] -= 26 * u
    q["sx"] *= 1 + 0.10 * u


@EFFECTS.add(linger=0.5, blow=0.16)
def explode(p, q, now):
    """Swell and burst."""
    u = smoothstep(-0.12, 0.15, now.after)
    if now.after < 0.16:
        q["sx"] *= 1 + 0.15 * u
        q["sy"] *= 1 + 0.15 * u
        q["dx"] += 3.0 * u * math.sin(now.t * 71)
        q["light"] *= 1 + 0.9 * u
    else:
        q["sx"] *= 1.15
        q["sy"] *= 1.15
        q["blast"] = min(1.0, (now.after - 0.16) / 0.95)


@EFFECTS.add(linger=0.2)
def fade(p, q, now):
    """Fade until it is hardly there."""
    u = smoothstep(-0.10, 0.90, now.after)
    q["alpha"] *= 1 - 0.80 * u
    q["blur"] += 1.6 * u


@EFFECTS.add()
def fall(p, q, now):
    """Fall out of the verse."""
    u = max(0.0, now.after - 0.02)
    q["dy"] += 620 * u * u
    q["rot"] += 34 * u


@EFFECTS.add(linger=0.35)
def fit(p, q, now):
    """Lock its pieces into place, one by one."""
    q["tiles"] = "locked", min(1.0, max(0.0, (now.since + 0.08) / 0.85))


@EFFECTS.add(linger=0.2)
def flap(p, q, now):
    """Go through its letters like the board of a station."""
    q["flaps"] = min(1.0, max(0.0, (now.since + 0.20) / 0.80))


@EFFECTS.add()
def flee(p, q, now):
    """Run away with the wind."""
    lean, run = smoothstep(-0.18, 0.06, now.after), max(0.0, now.after - 0.04)
    q["skew"] += 0.20 * lean
    q["dx"] += -14 * p["unit"] * lean * math.exp(-run * 9) + 2300 * run**2
    q["blur_x"] += min(46.0, 170 * run)
    q["alpha"] *= 1 - smoothstep(0.42, 0.72, run)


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


@EFFECTS.add(linger=0.45)
def forget(p, q, now):
    """Lose its letters here and there."""
    u = smoothstep(-0.05, 1.05, now.after)
    q["forget"] = u
    q["blur"] += 3.0 * u


@EFFECTS.add()
def freeze(p, q, now):
    """Freeze over."""
    q["freeze"] = smoothstep(-0.25, 0.55, now.after)


def form_from_dust(p, q, now):
    """Enter as dust that comes together."""
    return from_dust(q, (now.since + 0.55) / 0.75)


@EFFECTS.add(entrance=form_from_dust)
def gather(p, q, now):
    """Form out of dust, instead of entering like the verse."""


@EFFECTS.add(linger=0.4)
def glare(p, q, now):
    """Be blown out by too much light."""
    u = smoothstep(-0.20, 0.85, now.after)
    q["light"] *= 1 + 4.5 * u * u
    q["blur"] += 2.4 * u
    q["sx"] *= 1 + 0.03 * u


@EFFECTS.add()
def greet(p, q, now):
    """Wave like a hand."""
    q["rot"] += 7.5 * math.sin(max(now.since, 0.0) * 13) * math.exp(-max(now.since - 0.15, 0.0) * 1.9) * smoothstep(0.0, 0.12, now.since)


@EFFECTS.add()
def grow(p, q, now):
    """Grow slightly."""
    u = ease_out((now.after + 0.20) / 0.6)
    growth = min(0.11, 24 / p["width"])
    q["sx"] *= 1 + growth * u
    q["sy"] *= 1 + growth * u


@EFFECTS.add(linger=0.35, blow=0.20)
def hammer(p, q, now):
    """Swing back and strike the verse twice."""
    d = now.after
    swing = smoothstep(-0.16, 0.10, d) * (1 - min(max((d - 0.13) / 0.07, 0.0), 1.0) ** 2)
    again = smoothstep(0.30, 0.44, d) * (1 - min(max((d - 0.46) / 0.06, 0.0), 1.0) ** 2)
    q["rot"] -= 5 * swing + 2.5 * again
    q["dy"] -= 0.55 * p["x_height"] * swing + 0.28 * p["x_height"] * again
    for at in (0.20, 0.52):
        hit = d - at
        if hit > 0:
            q["dy"] += 9 * p["unit"] * math.exp(-hit * 9) * math.cos(hit * 30)
            impact(q, hit, 5.0, p["seed"])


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


@EFFECTS.add(linger=0.4)
def implode(p, q, now):
    """Collapse into itself and leave only its outline."""
    u = smoothstep(-0.05, 0.38, now.after) ** 2
    size = 1 - 0.94 * u
    if u:
        q["echoes"] += [(0.0, 0.0, 0.95 * u, 1 / size, 0.3, {"hollow": 1.0, "light": 1.0})]
    q["sx"] *= size
    q["sy"] *= size
    q["light"] *= 1 + 2.2 * u


@EFFECTS.add()
def key(p, q, now):
    """Turn like a key, in two clicks."""
    first, second = ease_out((now.after + 0.10) / 0.20), ease_out((now.after - 0.22) / 0.22)
    q["turn"] = ("x", math.pi * (0.30 * first + 1.70 * second))
    impact(q, now.after - 0.10, 1.6, p["seed"])
    impact(q, now.after - 0.44, 3.0, p["seed"])


@EFFECTS.add()
def laugh(p, q, now):
    """Jump letter by letter."""
    q["hop"] = 0.24 * p["x_height"] * smoothstep(-0.05, 0.15, now.since) * mix(1.0, 0.35, smoothstep(0.6, 1.6, now.after))


@EFFECTS.add()
def lift(p, q, now):
    """Rise like a cloth in the wind."""
    u = ease_out((now.after + 0.1) / 0.7)
    q["dy"] -= 20 * u
    q["rot"] -= 4.0 * u
    q["wave"] = 5.0 * p["unit"] * u * (0.35 + 0.65 * math.exp(-max(now.after, 0) * 1.4))


@EFFECTS.add(linger=0.3)
def loop(p, q, now):
    """Go round a full loop."""
    u = smoothstep(-0.12, 0.62, now.after)
    q["rot"] += 360 * u
    q["dx"] += 0.55 * p["x_height"] * math.sin(2 * math.pi * u)
    q["dy"] -= 0.40 * p["x_height"] * (1 - math.cos(2 * math.pi * u))


@EFFECTS.add()
def marble(p, q, now):
    """Turn into marble."""
    q["marble"] = smoothstep(-0.15, 0.40, now.since)


@EFFECTS.add()
def metal(p, q, now):
    """Turn into steel."""
    q["metal"] = smoothstep(-0.20, 0.30, now.since)


@EFFECTS.add(linger=0.3)
def mirage(p, q, now):
    """Shimmer in the distance until it is hardly there."""
    u = smoothstep(-0.20, 0.90, now.after)
    q["ripple"] += 7.0 * p["unit"] * u
    q["sy"] *= 1 + 0.16 * u + 0.05 * u * math.sin(now.t * 5.3)
    q["dy"] -= 0.20 * p["x_height"] * u
    q["blur"] += 2.2 * u
    q["alpha"] *= 1 - u * (0.62 + 0.16 * math.sin(now.t * 7.1))


@EFFECTS.add(linger=0.3)
def mirror(p, q, now):
    """See its own reflection, which lies down and fades away before it reaches the row below."""
    u = smoothstep(-0.10, 0.45, now.since)
    if u:
        depth, tall = p["room"] - 0.10 * p["x_height"], 1.9 * p["x_height"]
        squash = min(1.0, max(0.3, depth / tall))
        far = (1 + squash) * p["pivot"] + mix(0.55, 0.12, u) * p["x_height"]
        reach = 1.2 * max(depth, 1.0) / squash if depth < tall else 0.0
        q["echoes"] += [(0.0, far, (1 - 0.5 * squash) * u, 1.0, squash, {"turn": ("x", math.pi - math.acos(squash)), "ripple": 1.6 * p["unit"], "fade": reach})]


@EFFECTS.add(linger=0.3)
def miss(p, q, now):
    """Lose one letter, which fades and leaves its gap."""
    count = sum(letter.isalpha() for letter in p["text"])
    gap, u = (count // 2 / count, (count // 2 + 1) / count), smoothstep(-0.05, 0.75, now.after)
    if u:
        q["echoes"] += [(0.0, 0.22 * p["x_height"] * u, 1 - u, 1.0, 7.0 * u, {"part": ("inside", *gap)})]
        q["part"] = "outside", *gap


@EFFECTS.add(linger=0.2)
def multiply(p, q, now):
    """Scatter small copies all around."""
    for k in range(14):
        u = ease_out((now.since - 0.035 * k) / 0.45)
        a = 2.39996 * k + 6.28 * p["seed"]
        reach = 0.80 + 0.34 * ((k * 0.618) % 1)
        x, y = (0.5 * p["width"] + 0.55 * p["x_height"]) * reach * math.cos(a), 1.15 * p["x_height"] * reach * math.sin(a)
        q["echoes"] += [(x * u, y * u + 3 * math.sin(now.t * 1.7 + k), 0.46 * u, 0.20 + 0.12 * ((k * 0.382) % 1), 0.5)]


@EFFECTS.add()
def open_(p, q, now):
    """Open like a door."""
    q["open"] = 1.02 * smoothstep(0.02, 0.60, now.after)


@EFFECTS.add(linger=0.35)
def pierce(p, q, now):
    """Be run through by a spear of light."""
    q["pierce"] = min(1.0, max(0.0, (now.after + 0.10) / 0.42))
    impact(q, now.after - 0.02, 4.0, p["seed"])


@EFFECTS.add(linger=0.3)
def pile(p, q, now):
    """Gather copies that fall and pile up next to it, on the outer side of the frame."""
    side = -1 if p["cx"] < 960 else 1
    for n in range(12):
        u = min(max((now.since + 0.05 - 0.07 * n) / 0.20, 0.0), 1.0)
        if u:
            x = side * ((0.65 + 0.285 * (n % 2)) * p["width"] + 7 * math.sin(n * 2.4))
            y = 0.42 * p["x_height"] - 0.40 * p["x_height"] * (n // 2)
            q["echoes"] += [(x, y - 2.2 * p["x_height"] * (1 - u * u), 0.80 * u, 0.26, 0.2, {"rot": 7 * math.sin(n * 4.1)})]


@EFFECTS.add(linger=0.3)
def project(p, q, now):
    """Cast two images of itself ahead, which grow until they fade."""
    for at in (-0.12, 0.26):
        u = (now.after - at) / 0.62
        if 0 < u < 1:
            q["echoes"] += [(0.0, 0.0, 0.42 * (1 - u) ** 1.2, 1 + 1.10 * ease_out(u), 0.5 + 5.0 * u)]
            q["light"] *= 1 + 0.5 * math.exp(-9 * u)


@EFFECTS.add()
def push(p, q, now):
    """Push aside all the words of the verse that have this tag, when the last one ends."""
    u = smoothstep(0.02, 0.6, now.t - max(word["end"] for word in now.verse["words"] if word["effect"] == "push"))
    q["dx"] += 62 * u
    q["rot"] += 2.0 * u


@EFFECTS.add(linger=0.3)
def race(p, q, now):
    """Beat faster and faster, like a heart in distress."""
    d = max(now.since - 0.05, 0.0)
    beat = math.exp(-((((1.3 * d + 0.85 * d * d) % 1 - 0.22) / 0.13) ** 2)) * smoothstep(0.0, 0.2, d)
    q["sx"] *= 1 + 0.045 * beat
    q["sy"] *= 1 + 0.065 * beat
    q["light"] *= 1 + 0.35 * beat


@EFFECTS.add(linger=0.4)
def reach(p, q, now):
    """Stretch towards something and fall short."""
    pull = smoothstep(-0.20, 0.30, now.after) * (1 - smoothstep(0.42, 0.54, now.after))
    back = max(0.0, now.after - 0.54)
    u = pull - 0.22 * math.exp(-back * 7) * math.sin(back * 24) * (back > 0)
    q["sx"] *= 1 + 0.20 * u
    q["dx"] += 0.10 * p["width"] * u + 1.6 * pull * math.sin(now.t * 63)
    q["skew"] += 0.13 * u


@EFFECTS.add()
def recede(p, q, now):
    """Move away."""
    u = smoothstep(0.0, 0.75, now.after)
    q["sx"] *= mix(1.0, 0.36, u)
    q["sy"] *= mix(1.0, 0.36, u)
    q["dy"] -= 22 * u
    q["blur"] += 2.0 * u
    q["alpha"] *= 1 - 0.55 * u


@EFFECTS.add(linger=0.4)
def replace(p, q, now):
    """Have its letters replaced by others of new wood, one by one."""
    count = max(1, sum(letter.isalpha() for letter in p["text"]))
    steps = [min(1.0, max(0.0, (now.since - 0.10 - 0.055 * k) / 0.28)) for k in range(count)]
    done, begun, new = sum(u >= 1 for u in steps), sum(u > 0 for u in steps), {"tone": "wood"}
    if done:
        q["echoes"] += [(0.0, 0.0, 1.0, 1.0, 0.0, {"part": ("inside", 0.0, done / count), **new})]
    for k in range(done, begun):
        u, slot = steps[k], ("inside", k / count, (k + 1) / count)
        q["echoes"] += [(0.0, 0.55 * p["x_height"] * u * u, 1 - u, 1.0, 5.0 * u, {"part": slot})]
        q["echoes"] += [(0.0, -0.45 * p["x_height"] * (1 - u) ** 2, u, 1.0, 1.5 * (1 - u), {"part": slot, **new})]
    if begun:
        q["part"] = "outside", 0.0, begun / count


@EFFECTS.add()
def resist(p, q, now):
    """Start to unravel and recover."""
    q["threads"] = 0.62 * smoothstep(0.0, 0.32, now.after) * (1 - smoothstep(0.42, 0.66, now.after))


@EFFECTS.add()
def ripple(p, q, now):
    """Ripple like water."""
    q["ripple"] += 4.2 * p["unit"] * smoothstep(-0.15, 0.45, now.since)


@EFFECTS.add(linger=0.4)
def rust(p, q, now):
    """Rust."""
    q["rust"] = smoothstep(-0.35, 0.95, now.after)


@EFFECTS.add(linger=0.35)
def sag(p, q, now):
    """Droop with tiredness."""
    u = smoothstep(-0.15, 0.95, now.after + 0.1)
    q["arc"] = -0.36 * p["x_height"] * u
    q["dy"] += 0.10 * p["x_height"] * u
    q["light"] *= 1 - 0.30 * u


@EFFECTS.add(linger=0.35)
def scan(p, q, now):
    """Be measured by a line of light."""
    q["scan"] = min(1.0, max(0.0, (now.after + 0.22) / 0.62))


@EFFECTS.add(linger=0.3)
def scramble(p, q, now):
    """Lose its order until it cannot be read."""
    q["tiles"] = "scrambled", smoothstep(-0.05, 0.45, now.after)


@EFFECTS.add(linger=0.5)
def sew(p, q, now):
    """Be sewn together along the cut that divides it."""
    q["seam"] = smoothstep(-0.12, 0.10, now.since), min(1.0, max(0.0, (now.since - 0.05) / 0.90))


@EFFECTS.add()
def shatter(p, q, now):
    """Break into pieces."""
    q["shards"] = 0.30 * ease_out((now.after + 0.05) / 0.16) + 1.55 * max(0.0, now.after - 0.24) ** 1.15
    q["alpha"] *= 1 - smoothstep(0.62, 1.25, now.after)


@EFFECTS.add(linger=0.3)
def shed(p, q, now):
    """Run away from itself and leave its empty outline behind."""
    lean, run = smoothstep(-0.18, 0.06, now.after), max(0.0, now.after - 0.04)
    x = -14 * p["unit"] * lean * math.exp(-run * 9) + 1900 * run**2
    if lean:
        q["echoes"] += [(x, 0.0, 1 - smoothstep(0.42, 0.75, run), 1.0, 0.0, {"skew": 0.20 * lean, "blur_x": min(46.0, 150 * run), "hollow": 0.0})]
    q["hollow"] = min(1.0, 2.0 * lean)
    q["alpha"] *= mix(1.0, 0.85, lean)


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


@EFFECTS.add(linger=0.35)
def shut(p, q, now):
    """Lose the light as if a door closed on it."""
    q["shade"] = smoothstep(-0.25, 0.75, now.after)


@EFFECTS.add(linger=0.4)
def sign(p, q, now):
    """Be signed with a pen."""
    q["sign"] = 1.02 * smoothstep(-0.12, 0.50, now.after)


@EFFECTS.add()
def sink(p, q, now):
    """Sink."""
    u = smoothstep(0.05, 1.0, now.after + 0.2)
    q["dy"] += 58 * u
    q["rot"] += 5 * u
    q["alpha"] *= 1 - 0.12 * u


@EFFECTS.add(linger=0.35)
def slope(p, q, now):
    """Tilt like a slope and slip down."""
    u, slip = ease_out((now.after + 0.18) / 0.40), max(0.0, now.after - 0.25)
    angle = 6.0 * u
    q["rot"] += angle
    q["dx"] += 95 * slip**2 * math.cos(math.radians(angle))
    q["dy"] += 95 * slip**2 * math.sin(math.radians(angle)) - 5 * u


@EFFECTS.add()
def smear(p, q, now):
    """Smear sideways."""
    q["smear"] = smoothstep(-0.05, 0.60, now.after)


@EFFECTS.add(linger=0.3)
def smile(p, q, now):
    """Curve into a smile."""
    q["arc"] = 0.34 * p["x_height"] * smoothstep(-0.25, 0.40, now.after)


@EFFECTS.add(linger=0.3)
def snow(p, q, now):
    """Gather snow on its letters."""
    q["snow"] = smoothstep(-0.10, 1.10, now.since)


@EFFECTS.add(linger=0.4)
def soul(p, q, now):
    """Let its ghost rise out of it."""
    u = smoothstep(-0.05, 1.10, now.after)
    if u:
        ghost = 0.75 * math.sin(math.pi * min(1.0, 0.12 + 0.88 * u)) ** 0.8
        q["echoes"] += [(6 * math.sin(now.t * 2.1), -1.15 * p["x_height"] * u, ghost, 1 + 0.10 * u, 1.0 + 5.5 * u)]
    q["hollow"] = 0.80 * smoothstep(0.0, 0.70, now.after)


@EFFECTS.add(linger=0.6)
def spark(p, q, now):
    """Throw sparks like a firework."""
    u = min(1.0, (now.after + 0.10) / 1.25)
    if u > 0:
        q["echoes"] += [(0.0, 0.0, 1.0, 1.0, 0.0, {"blast": 0.06 + 0.94 * u})]
        q["light"] *= 1 + 1.1 * math.exp(-u * 6)


@EFFECTS.add()
def spin(p, q, now):
    """Turn around the horizontal axis."""
    q["turn"] = ("x", 2 * math.pi * smoothstep(-0.14, 0.36, now.after))


@EFFECTS.add()
def split(p, q, now):
    """Cut the word in two."""
    q["cut"] = 12 * p["unit"] * ease_out((now.after + 0.05) / 0.3)


@EFFECTS.add()
def spotlight(p, q, now):
    """Be searched by a lamp in the dark."""
    q["spotlight"] = smoothstep(-0.12, 0.10, now.since), 0.5 + 0.42 * math.sin(now.since * 4.2 - 1.2)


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


@EFFECTS.add(linger=0.4, blow=0.12)
def stamp(p, q, now):
    """Take the blow of a rubber stamp."""
    u = min(1.0, max(0.0, (now.after + 0.06) / 0.18))
    q["stamp"] = u
    q["rot"] -= 4.0 * smoothstep(0.9, 1.0, u)
    impact(q, now.after - 0.12, 4.0, p["seed"])


@EFFECTS.add()
def strike(p, q, now):
    """Cross out the word."""
    q["strike"] = ease_out((now.after + 0.04) / 0.34)


@EFFECTS.add(linger=0.3)
def teeter(p, q, now):
    """Lose the balance and find it again."""
    d = max(now.since - 0.10, 0.0)
    q["rot"] += 8.5 * math.sin(d * 5.2) * smoothstep(0.0, 0.35, d) * math.exp(-max(d - 0.9, 0.0) * 1.8)
    q["dy"] += 2.0 * math.sin(d * 10.4) * smoothstep(0.0, 0.35, d)


@EFFECTS.add()
def threads(p, q, now):
    """Unravel."""
    q["threads"] = 0.80 * smoothstep(0.0, 1.0, now.after)


@EFFECTS.add(linger=0.4, blow=0.0)
def thunder(p, q, now):
    """Be struck by lightning."""
    strokes = [(now.after - at, power) for at, power in ((-0.04, 1.0), (0.10, 0.75), (0.27, 0.55))]
    flash = max(power * math.exp(-13 * d) if d > 0 else 0.0 for d, power in strokes)
    q["bolt"] = flash if flash > 0.02 else 0.0
    q["light"] *= 1 + 2.4 * flash
    impact(q, now.after, 8.0, p["seed"])


@EFFECTS.add(linger=0.4)
def tick(p, q, now):
    """Turn in jumps like the hand of a clock."""
    for step in range(4):
        d = now.after + 0.16 - 0.25 * step
        if d > 0:
            q["rot"] += 3.4 * (1 - math.exp(-d * 38) * math.cos(d * 60))


@EFFECTS.add(linger=0.3)
def trace(p, q, now):
    """Have a star run along its strokes and leave them lit."""
    u = (now.since - 0.10) / 0.95
    q["trace"] = 1.35 * min(max(u, 0.0), 1.0), smoothstep(0.0, 0.10, u)
    q["light"] *= 1 + 0.35 * smoothstep(0.2, 1.0, u)


@EFFECTS.add(linger=0.4, blow=0.30)
def trap(p, q, now):
    """Open like jaws and snap shut."""
    q["jaws"] = 0.34 * p["x_height"] * smoothstep(-0.12, 0.18, now.after) * (1 - min(max((now.after - 0.25) / 0.05, 0.0), 1.0))
    impact(q, now.after - 0.30, 6.0, p["seed"])


@EFFECTS.add()
def tremble(p, q, now):
    """Tremble."""
    s = p["seed"]
    a = (1.0 if now.verse["intense"] else 0.6) * mix(1.0, 0.45, smoothstep(0.3, 1.4, now.after))
    q["dx"] += a * 4 * math.sin(now.t * 47 + s * 9)
    q["dy"] += a * 3 * math.sin(now.t * 59 + s * 5)
    q["rot"] += a * 1.6 * math.sin(now.t * 47 + s)


@EFFECTS.add(linger=1.6)
def unchain(p, q, now):
    """Break the chain that holds the word, which is left free."""
    q["chain"] = ease_out((now.since + 0.10) / 0.40), max(0.0, now.after - 0.25) / 1.10
    free = max(0.0, now.after - 0.25)
    if free:
        impact(q, free, 5.0, p["seed"])
        q["dy"] -= 0.16 * p["x_height"] * ease_out(free / 0.9)
        q["light"] *= 1 + 0.55 * math.exp(-free * 2.2) + 0.12
        if q["chain"][1] >= 1:
            q["chain"] = 0.0, 0.0


@EFFECTS.add()
def unmirror(p, q, now):
    """Lose the reflection."""
    q["mirror_alpha"] *= 1 - 0.97 * smoothstep(0.3, 1.5, now.after)


@EFFECTS.add(linger=0.3)
def unroof(p, q, now):
    """Have its upper half torn off by the wind."""
    loose, run = smoothstep(-0.10, 0.12, now.after), max(0.0, now.after - 0.10)
    if loose:
        x, y = 1500 * run**2, -0.10 * p["x_height"] * loose - 330 * run + 160 * run**2
        turned = -2.5 * loose + 1.2 * loose * math.sin(now.t * 55) + 70 * run
        q["echoes"] += [(x, y, 1 - smoothstep(0.45, 0.80, run), 1.0, 0.0, {"part": ("above",), "rot": turned, "blur_x": min(16.0, 40 * run)})]
        q["part"] = ("below",)
    impact(q, now.after - 0.10, 4.0, p["seed"])


@EFFECTS.add()
def voice(p, q, now):
    """Vibrate like a sound wave."""
    q["voice"] = 0.42 * smoothstep(-0.05, 0.12, now.since) * mix(1.0, 0.30, smoothstep(0.35, 1.5, now.after))


@EFFECTS.add()
def wave(p, q, now):
    """Wave like a flag."""
    q["wave"] = 4.2 * p["unit"] * smoothstep(0.0, 0.40, now.since)


@EFFECTS.add(linger=0.5)
def wreck(p, q, now):
    """Pitch like a ship and go down."""
    d, u = max(now.since, 0.0), smoothstep(0.0, 1.05, now.after)
    q["rot"] += 5.5 * math.sin(d * 4.4) * smoothstep(0.0, 0.25, d) * (1 - 0.6 * u) + 11 * u
    q["dy"] += 0.07 * p["x_height"] * math.sin(d * 5.9) + 0.62 * p["x_height"] * u
    q["flood"] = 0.30 * smoothstep(0.0, 0.25, d) + 0.42 * u
