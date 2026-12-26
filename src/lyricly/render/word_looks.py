"""The deformations, textures and ways of breaking apart that a word can have.

Each one is a class that says when it acts and what it needs, and its drawing is in ``kernels/looks.cu``. The
animations switch it on by giving a value to its ``key`` in the state of the word.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry import frame
from .core import DEVICE, gaussian_blur

STROKE_DENSITY = 0.5
STROKE_DELAY = 0.45
STROKE_EDGE = 8.0


@dataclass
class Patch:
    """The pixels that a word can touch at the instant ``t``.

    ``place`` is the point of the word that each pixel sees, ``ink`` its opacity and ``color`` its colour. The centre
    of the word, which is turned ``rot`` degrees, is at ``left`` and ``top`` from the corner of the patch.
    """

    place: torch.Tensor
    ink: torch.Tensor
    color: torch.Tensor
    t: float
    rot: float
    left: float
    top: float


class Look:
    """One way of changing how a word ``p`` with the state ``q`` is drawn.

    The active looks go through every stage in the order of ``LOOKS``: ``bend`` moves the points where the word is
    read, ``read`` multiplies the ink, which starts at 1, by that of the word, ``tint`` changes the ink or the colour,
    and ``finish`` changes the ink after the word has been blurred. ``stages`` names those in which the look takes
    part, each with a kernel called ``<key>_<stage>``. Only the first active look with a ``read`` reads the word.

    ``neutral`` is the value of ``key`` that leaves the look off.
    """

    key, stages, neutral = None, (), 0.0

    def __init__(self, kernels, n1, n3):
        self.kernels, self.n1, self.n3 = kernels, n1, n3

    def active(self, q):
        """Tell whether the state of a word needs this look."""
        return q[self.key] != self.neutral

    def margins(self, p, q):
        """Room that the look needs around the word: left, right, above and below."""
        return 0.0, 0.0, 0.0, 0.0

    def values(self, p, q, patch):
        """What the kernels of the look receive after the arguments that they all have."""
        return float(q[self.key]),

    def run(self, stage, p, q, patch):
        """Change the patch in one stage, if the look takes part in it."""
        if stage in self.stages:
            size = patch.ink.shape
            self.kernels[f"{self.key}_{stage}"](*size, patch.place, patch.ink, patch.color, p["measures"], self.n1, self.n3, *size, float(patch.t), *self.values(p, q, patch))


def measure(p):
    """What the kernels need to know about a word, in the order of ``Word`` in ``looks.cu``."""
    return torch.tensor([p[key] for key in ("width", "height", "x_height", "unit", "base", "pivot", "seed")], device=DEVICE, dtype=torch.float32)


def image(p):
    """The drawing of a word and its size."""
    return p["img"], *p["img"].shape[1:]


def random(p, key):
    """Random numbers that are always the same for a word."""
    return torch.Generator().manual_seed(int(p["seed"] * 1e6) + key)


def break_glass(p, shatter):
    """Break a word into Voronoi shards, once."""
    if "glass" not in p:
        ink = p["img"][0]
        height, width = p["height"], p["width"]
        g = random(p, 5)
        side = 0.74 * max(p["x_height"], 62)
        nx, ny = max(3, round(width / side)), max(2, round(height / side))
        r = torch.rand(ny, nx, 2, generator=g)
        sx = (torch.arange(nx)[None] + 0.08 + 0.84 * r[..., 0]) / nx * width
        sy = (torch.arange(ny)[:, None] + 0.08 + 0.84 * r[..., 1]) / ny * height
        seeds = torch.stack((sx.reshape(-1), sy.reshape(-1)), 1).to(DEVICE)
        labels, fissures = torch.empty(ink.shape, dtype=torch.int32, device=DEVICE), torch.empty(ink.shape, device=DEVICE)
        shatter(*ink.shape, labels, fissures, seeds, len(seeds), *ink.shape)
        chance = torch.rand(len(seeds), 5, generator=g)
        ys, xs = ink.nonzero().unbind(1)
        owner = labels[ys, xs].long()
        weight = torch.zeros(len(seeds), device=DEVICE).index_add_(0, owner, ink[ys, xs])
        sides = torch.stack((xs, -xs - 1, ys, -ys - 1)).float()
        sides = torch.full((4, len(seeds)), math.inf, device=DEVICE).scatter_reduce_(1, owner.expand(4, -1), sides, "amin")
        kept = np.flatnonzero(weight.cpu().numpy() >= 25 * frame.density**2)
        left, right, top, bottom = (sides / frame.density).cpu().numpy()[:, kept]
        pieces = np.column_stack((kept, (left - right) / 2, (top - bottom) / 2, np.hypot(left + right, top + bottom) / 2, chance.numpy()[kept]))
        p["glass"] = dict(labels=labels, fissures=fissures, pieces=pieces, jumps=((chance[:, :2] - 0.5) * 2).contiguous().to(DEVICE))
    return p["glass"]


def spread(values, ink, cost, follow):
    """Carry the smallest values along the ink, adding ``cost`` for each pixel travelled."""
    while True:
        before = values.clone()
        for _ in range(64):
            follow(*ink.shape, values, ink, *ink.shape, cost)
        if torch.equal(values, before):
            return values


def trace_strokes(p, follow):
    """Find when a pen passes by each point of a word, from 0 to 1, once.

    The pen reaches the left end of each stroke as it advances, and from there the ink flows along the letters. The
    times come with the part of them that the edge of the fresh ink takes.
    """
    if "strokes" not in p:
        size = [max(2, round(p[key] * STROKE_DENSITY)) for key in ("height", "width")]
        ink = F.interpolate(p["img"][None], size, mode="area")[0, 0].gt(0.2).float().contiguous()
        columns = torch.arange(size[1], device=DEVICE, dtype=torch.float32).repeat(size[0], 1)
        ends = spread(columns.clone(), ink, 0.0, follow)
        path = spread(torch.where(columns - ends < 1, 0.0, 1e6), ink, 1.0, follow)
        times = ends + STROKE_DELAY * path
        first, last = times[ink > 0].aminmax()
        times = torch.where(ink > 0, (times - first) / (last - first).clamp(min=1), 2.0)
        for _ in range(6):
            times = torch.where(times < 2, times, -F.max_pool2d(-times[None], 3, 1, 1)[0])
        p["strokes"] = times.clamp(max=1).contiguous(), STROKE_EDGE * STROKE_DENSITY / max(float(last - first), 1.0)
    return p["strokes"]


def grains(p):
    """Points of ink that fly away, with two random numbers each, and the ink that each one carries."""
    if "grains" not in p:
        ys, xs = (p["img"][0] > 0.5).nonzero().unbind(1)
        g = random(p, 3)
        n = min(len(xs), 9000)
        k = torch.randperm(len(xs), generator=g)[:n].to(DEVICE)
        r = torch.rand(4, n, generator=g).to(DEVICE)
        p["grains"] = torch.stack(((xs[k] + r[0]) / frame.density, (ys[k] + r[1]) / frame.density, r[2], r[3])), min(len(xs) / n / frame.density**2, 2.6)
    return p["grains"]


class Ink(Look):
    """A word that no look tears apart."""

    key, stages = "ink", ("read",)

    def values(self, p, q, patch):
        return 1.0, *image(p)


class Cover(Look):
    """The word hidden, from below, behind the lower edge of its place."""

    key, stages = "cover", ("bend",)


class Ripple(Look):
    """The word seen through moving water."""

    key, stages = "ripple", ("bend",)

    def margins(self, p, q):
        return (2.6 * q["ripple"],) * 4


class Plume(Look):
    """The word as ink that the currents of still water carry away in curls."""

    key, stages = "plume", ("bend",)

    def margins(self, p, q):
        return (1.8 * p["x_height"] * q["plume"],) * 4


class Wave(Look):
    """The word as a cloth in the wind, held by its left side."""

    key, stages = "wave", ("bend",)

    def margins(self, p, q):
        return (1.4 * q["wave"],) * 4


class Drip(Look):
    """Drops that hang from the lower half of the letters."""

    key, stages = "drip", ("bend",)

    def margins(self, p, q):
        return 0.0, 0.0, 0.0, 90 * p["unit"]


class Cut(Look):
    """The two halves of the word sliding apart along a cut."""

    key, stages = "cut", ("bend",)

    def margins(self, p, q):
        return (q["cut"],) * 4


class Open(Look):
    """The word as the two leaves of a door."""

    key, stages = "open", ("bend",)


class Crack(Look):
    """Cracks that spread from a blow, with the pieces slightly out of place."""

    key, stages = "crack", ("bend",)

    def values(self, p, q, patch):
        glass = break_glass(p, self.kernels["shatter"])
        return float(q["crack"]), glass["labels"], glass["fissures"], glass["jumps"], *glass["labels"].shape


class Claw(Look):
    """Three slashes, incandescent while ``wound`` lasts."""

    key, stages = "claw", ("bend", "tint")

    def values(self, p, q, patch):
        return float(q["claw"]), float(q.get("wound", 0.0))


class Shards(Look):
    """The pieces of the word flying apart."""

    key, stages = "shards", ("read",)

    def margins(self, p, q):
        flight = 95 * p["unit"] * q["shards"]
        return flight, flight, flight, flight + 50 * p["unit"] * q["shards"] ** 2

    def values(self, p, q, patch):
        glass = break_glass(p, self.kernels["shatter"])
        pieces = self.fly(p, q, patch, glass["pieces"])
        return float(q["shards"]), *image(p), glass["labels"], torch.from_numpy(pieces).to(DEVICE), len(pieces)

    def fly(self, p, q, patch, pieces):
        """Place every piece in the patch: its centre, its reach, how it is turned, its centre in the word, its light and its label."""
        label, px, py, radius, *r = pieces.T
        e, u, rot, sx, sy = p["unit"], q["shards"], math.radians(patch.rot), q["sx"], q["sy"]
        ix, iy = px - 0.44 * p["width"], (py - 0.55 * p["height"]) * 1.6
        push = e * (16 + 60 * r[0]) * u / (np.hypot(ix, iy) + 0.4 * p["x_height"])
        gx = (px - p["width"] / 2) * sx + ix * push
        gy = (py - p["base"] + p["pivot"]) * sy + iy * push + 34 * e * (0.4 + r[1]) * u * u
        x, y = patch.left + gx * math.cos(rot) - gy * math.sin(rot), patch.top + gx * math.sin(rot) + gy * math.cos(rot)
        tilt, tumble = rot + np.radians((r[2] - 0.5) * 85 * u), (r[3] - 0.5) * 2.5 * u
        narrow = np.maximum(np.abs(np.cos(tumble)), 0.08)
        light = 1 + 1.3 * np.maximum(0.0, np.sin(tumble * 2.2 + r[4] * 6.3)) * min(u * 2.5, 1.0) - 0.35 * (1 - narrow)
        cosine, sine = np.cos(tilt), np.sin(tilt)
        reach = (radius * max(sx, sy) + 3) ** 2
        return np.column_stack((x, y, reach, cosine / sx / narrow, sine / sx / narrow, cosine / sy, sine / sy, px, py, light, label)).astype(np.float32)


class Smear(Look):
    """Wet ink dragged to the right."""

    key, stages = "smear", ("read",)

    def margins(self, p, q):
        return 0.0, 170 * p["unit"] * q["smear"], 0.0, 0.0

    def values(self, p, q, patch):
        return float(q["smear"]), *image(p)


class Threads(Look):
    """The word unravelling from its right side."""

    key, stages = "threads", ("read",)

    def margins(self, p, q):
        return 0.0, 1.3 * p["width"], 0.0, 0.0

    def values(self, p, q, patch):
        return float(q["threads"]), *image(p), p["seed"] * 78.2


class Hide(Look):
    """The word going down behind its line."""

    key, stages = "hide", ("read",)

    def values(self, p, q, patch):
        return float(q["hide"]), *image(p)


class Bars(Look):
    """Bars that come down over the word."""

    key, stages = "bars", ("tint",)


class Write(Look):
    """The part of the strokes of the word, from one moment of the pen to another, with the ink still wet at the tip."""

    key, stages, neutral = "write", ("tint",), (0.0, 1.0)

    def values(self, p, q, patch):
        strokes, edge = trace_strokes(p, self.kernels["follow"])
        return *map(float, q["write"]), strokes, *strokes.shape, edge


class Burn(Look):
    """Fire that eats the word and leaves an incandescent border."""

    key, stages = "burn", ("tint",)


class Hollow(Look):
    """The inside of the letters draining like a liquid."""

    key, stages = "hollow", ("tint",)

    def values(self, p, q, patch):
        spread = 1.9 * math.sqrt(p["unit"])
        return float(q["hollow"]), gaussian_blur(patch.ink[None], spread, spread)


class Freeze(Look):
    """Ice crystals that grow over the word from top to bottom."""

    key, stages = "freeze", ("tint",)

    def values(self, p, q, patch):
        return float(q["freeze"]), gaussian_blur(patch.ink[None], 5 * p["unit"], 5 * p["unit"])


class Ember(Look):
    """Embers that breathe inside the letters."""

    key, stages = "ember", ("tint",)


class Strike(Look):
    """A brush stroke that crosses out the word."""

    key, stages = "strike", ("tint",)


class Shine(Look):
    """A gleam that crosses the word, at a fraction of its width."""

    key, stages, neutral = "shine", ("tint",), None


class Dust(Look):
    """The word turning, from left to right, into dust that the wind carries away."""

    key, stages = "dust", ("tint",)

    def margins(self, p, q):
        return 40, 400 * math.sqrt(p["unit"]), 130 * p["unit"], 60 * p["unit"]

    def values(self, p, q, patch):
        amount, rot = q["dust"] * 1.62 - 0.06, math.radians(patch.rot)
        points, weight = grains(p)
        canvas = torch.zeros_like(patch.ink)
        self.kernels["fly"].scatter(
            points.shape[1], canvas, p["measures"], self.n1, self.n3, points, points.shape[1], *canvas.shape, amount, weight,
            patch.left, patch.top, math.cos(rot), math.sin(rot), float(q["sx"]), float(q["sy"]),
        )
        return amount, gaussian_blur(canvas[None], 0.55, 0.55)


class Blast(Look):
    """The word blown into incandescent sparks that fly away from its centre and cool down, or into sand."""

    key, stages = "blast", ("tint",)

    def margins(self, p, q):
        return (40 + 500 * math.sqrt(p["unit"]) * (1 - (1 - q["blast"]) ** 3),) * 4

    def values(self, p, q, patch):
        rot = math.radians(patch.rot)
        points, weight = grains(p)
        canvas = torch.zeros_like(patch.ink)
        self.kernels["blast"].scatter(
            points.shape[1], canvas, p["measures"], points, points.shape[1], *canvas.shape, float(q["blast"]), float(q["grit"]), weight,
            patch.left, patch.top, math.cos(rot), math.sin(rot), float(q["sx"]), float(q["sy"]),
        )
        return float(q["blast"]), float(q["grit"]), gaussian_blur(canvas[None], 0.6, 0.6) + 0.5 * gaussian_blur(canvas[None], 2.6, 2.6)


class Arc(Look):
    """The line of the word curved like a smile or, when it is negative, sagging at its ends. It is a length."""

    key, stages = "arc", ("bend",)

    def margins(self, p, q):
        return 0.0, 0.0, abs(q["arc"]), abs(q["arc"])


class Hop(Look):
    """A bump that runs along the letters and makes them jump. It is a length."""

    key, stages = "hop", ("bend",)

    def margins(self, p, q):
        return 0.0, 0.0, q["hop"], 0.0


class Voice(Look):
    """The letters stretched up and down like the wave of a voice."""

    key, stages = "voice", ("bend",)

    def margins(self, p, q):
        return 0.0, 0.0, 1.2 * p["x_height"] * q["voice"], 0.9 * p["x_height"] * q["voice"]


class Jaws(Look):
    """The two halves of the word apart, with teeth in between. It is the length that each one moves."""

    key, stages = "jaws", ("bend",)

    def margins(self, p, q):
        return 0.0, 0.0, q["jaws"], q["jaws"]


class Tiles(Look):
    """The word cut into columns: how much they have locked together, or how much they are scrambled."""

    key, stages, neutral = "tiles", ("bend",), ("locked", 1.0)

    def margins(self, p, q):
        return 0.0, 0.0, 0.8 * p["x_height"], 0.8 * p["x_height"]

    def values(self, p, q, patch):
        kind, amount = q["tiles"]
        return float(amount), int(kind == "locked")


class Floors(Look):
    """The word built from below: how much of it stands."""

    key, stages, neutral = "floors", ("bend",), 1.0

    def margins(self, p, q):
        return 0.0, 0.0, p["x_height"], 0.0


class Flaps(Look):
    """The word as the flaps of a board: how much of their turns they have done."""

    key, stages, neutral = "flaps", ("bend",), 1.0


class Part(Look):
    """A part of the word: ``above`` or ``below`` a tear, or ``inside`` or ``outside`` two fractions of the width."""

    key, stages, neutral = "part", ("bend",), None

    def values(self, p, q, patch):
        kind, *limits = q["part"]
        return *(limits or (0.0, 1.0)), ("above", "below", "inside", "outside").index(kind)


class Flood(Look):
    """Water that rises over the word."""

    key, stages = "flood", ("bend", "tint")

    def margins(self, p, q):
        return (0.5 * p["x_height"],) * 4


class Pierce(Look):
    """A spear of light that goes through the word and leaves it open."""

    key, stages = "pierce", ("bend", "tint")

    def margins(self, p, q):
        return 2.6 * p["x_height"], 2.6 * p["x_height"], 0.0, 0.0


class Forget(Look):
    """The letters going out here and there."""

    key, stages = "forget", ("tint",)


class Snow(Look):
    """Snow that settles on the letters."""

    key, stages = "snow", ("tint",)

    def margins(self, p, q):
        return 0.0, 0.0, 0.25 * p["x_height"], 0.0

    def values(self, p, q, patch):
        return float(q["snow"]), patch.ink.clone(memory_format=torch.contiguous_format)


class Bury(Look):
    """A drift of snow, or of sand, that swallows the lower part of the word."""

    key, stages = "bury", ("tint",)

    def margins(self, p, q):
        return 0.9 * p["x_height"], 0.9 * p["x_height"], 0.0, 0.45 * p["x_height"]

    def values(self, p, q, patch):
        return float(q["bury"]), float(q["grit"])


class Chain(Look):
    """A steel chain that closes over the word and, after that, how much it has broken."""

    key, stages, neutral = "chain", ("tint",), (0.0, 0.0)

    def margins(self, p, q):
        fall = p["x_height"] * q["chain"][1]
        return 0.9 * p["x_height"] + 2 * fall, 0.9 * p["x_height"] + 2 * fall, 0.3 * p["x_height"], 0.3 * p["x_height"] + 9 * fall

    def values(self, p, q, patch):
        return tuple(map(float, q["chain"]))


class Circle(Look):
    """A red pen that draws a circle around the word."""

    key, stages = "circle", ("tint",)

    def margins(self, p, q):
        return (0.85 * p["x_height"],) * 4


class Stamp(Look):
    """A rubber stamp that falls on the word: its frame and its worn red ink."""

    key, stages = "stamp", ("tint",)

    def margins(self, p, q):
        room = 0.45 * p["x_height"] + (p["width"] * 0.5 + 0.4 * p["x_height"]) * 0.9 * (1 - q["stamp"] ** 2)
        return room, room, 0.8 * p["x_height"], 0.9 * p["x_height"]


class Sign(Look):
    """A pen that signs below the word."""

    key, stages = "sign", ("tint",)

    def margins(self, p, q):
        return 0.4 * p["x_height"], 0.6 * p["x_height"], 0.0, 0.8 * p["x_height"]


class Bolt(Look):
    """A lightning bolt that falls on the word."""

    key, stages = "bolt", ("tint",)

    def margins(self, p, q):
        return 1.5 * p["x_height"], 1.5 * p["x_height"], 9.0 * p["x_height"], 0.0


class Dawn(Look):
    """The light of the sun behind the word."""

    key, stages = "dawn", ("tint",)

    def margins(self, p, q):
        return 1.8 * p["x_height"], 1.8 * p["x_height"], 1.8 * p["x_height"], 0.6 * p["x_height"]


class Alarm(Look):
    """The red beam of a siren that goes round."""

    key, stages = "alarm", ("tint",)

    def margins(self, p, q):
        return (0.7 * p["x_height"],) * 4

    def values(self, p, q, patch):
        return float(q["alarm"]), gaussian_blur(patch.ink[None], 9 * p["unit"], 9 * p["unit"])


class Shade(Look):
    """The shadow that closes on the word from both sides."""

    key, stages = "shade", ("tint",)


class Fade(Look):
    """The word fading away as it rises from its line. It is the height at which nothing is left."""

    key, stages = "fade", ("tint",)


class Trace(Look):
    """A light that runs along the strokes: how far it is and its strength."""

    key, stages, neutral = "trace", ("tint",), (0.0, 0.0)

    def values(self, p, q, patch):
        strokes, _ = trace_strokes(p, self.kernels["follow"])
        return *map(float, q["trace"]), strokes, *strokes.shape


class Rust(Look):
    """Iron that rust eats."""

    key, stages = "rust", ("tint",)


class Scan(Look):
    """A line of light that measures the word and leaves a ruler below."""

    key, stages = "scan", ("tint",)

    def margins(self, p, q):
        return 0.5 * p["x_height"], 0.6 * p["x_height"], 0.3 * p["x_height"], 0.7 * p["x_height"]


class Metal(Look):
    """Brushed steel crossed by a sheen."""

    key, stages = "metal", ("tint",)


class Marble(Look):
    """Polished marble with its veins."""

    key, stages = "marble", ("tint",)


class Seam(Look):
    """A cut along the word that a thread sews up: how open it is and how far the thread has gone."""

    key, stages, neutral = "seam", ("bend", "tint"), (0.0, 0.0)

    def margins(self, p, q):
        return (0.3 * p["x_height"],) * 4

    def values(self, p, q, patch):
        return tuple(map(float, q["seam"]))


class Spotlight(Look):
    """The word in the dark under a round light: its strength, and where it is, at a fraction of the width."""

    key, stages, neutral = "spotlight", ("tint",), (0.0, 0.0)

    def margins(self, p, q):
        return (1.2 * p["x_height"],) * 4

    def values(self, p, q, patch):
        return tuple(map(float, q["spotlight"]))


class Candle(Look):
    """The light of a candle below the word."""

    key, stages = "candle", ("tint",)


class Stain(Look):
    """Ink that spreads through paper."""

    key, stages = "stain", ("finish",)

    def values(self, p, q, patch):
        return float(q["stain"]), gaussian_blur(patch.ink[None], 13 * p["unit"], 13 * p["unit"])


LOOKS = (
    Cover, Ripple, Plume, Wave, Arc, Hop, Voice, Drip, Cut, Open, Crack, Claw, Jaws, Tiles, Floors, Flaps, Part, Flood, Pierce, Shards, Smear, Threads, Hide, Bars, Write, Burn, Hollow, Freeze, Ember, Metal, Marble, Rust, Candle, Alarm, Shade, Fade, Trace,
    Spotlight, Strike, Shine, Forget, Snow, Bury, Chain, Circle, Stamp, Sign, Seam, Scan, Dawn, Bolt, Dust, Blast, Stain,
)
