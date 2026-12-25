"""The deformations, textures and ways of breaking apart that a word can have.

Each one is a class with everything that it needs. The animations switch it on by giving a value to its ``key`` in
the state of the word.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..easing import mix, smoothstep
from ..geometry import frame
from .core import color, DEVICE, gaussian_blur, pixel_centers, sample_image, sample_noise, smoothstep_t
from .kernels import load

EMBER_GLOW = 2.6, 0.80, 0.16
FROST = 0.86, 1.10, 1.30
STRIKE_INK = 1.25, 0.34, 0.10


@dataclass
class Patch:
    """The pixels that a word can touch at the instant ``t``.

    ``x`` and ``y`` are the point of the word that each pixel sees, ``ex`` and ``ey`` its offset from the centre of
    the word on screen, where the word is turned ``rot`` degrees, ``a`` its ink and ``c`` its colour. A look can
    leave here other values for its next stages.
    """

    x: torch.Tensor
    y: torch.Tensor
    ex: torch.Tensor
    ey: torch.Tensor
    rot: float
    t: float
    c: torch.Tensor
    a: torch.Tensor | None = None


class Look:
    """One way of changing how a word ``p`` with the state ``q`` is drawn.

    The active looks go through every stage in the order of ``LOOKS``: ``bend``, ``read``, ``tint`` and ``finish``.
    ``read(p, q, patch)`` puts the ink of the word in ``patch.a``, and only the first active look that defines it
    is used. ``neutral`` is the value of ``key`` that leaves the look off, and ``plain`` says that the kernel of the
    words without deformations can draw it too.
    """

    key, neutral, plain = None, 0.0, False
    read = None

    def __init__(self, n1, n3):
        self.n1, self.n3 = n1, n3

    def active(self, q):
        """Tell whether the state of a word needs this look."""
        return bool(q[self.key])

    def margins(self, p, q):
        """Room that the look needs around the word: left, right, above and below."""
        return 0.0, 0.0, 0.0, 0.0

    def bend(self, p, q, patch):
        """Move the points ``patch.x`` and ``patch.y`` where the word is read."""

    def tint(self, p, q, patch):
        """Change the ink ``patch.a`` or the colour ``patch.c``."""

    def finish(self, p, q, patch):
        """Change the ink after the word has been blurred."""


def read_ink(p, q, patch):
    """Read a word that no look tears apart."""
    patch.a = sample_image(p["img"], patch.x, patch.y)[0]


def random(p, key):
    """Random numbers that are always the same for a word."""
    return torch.Generator().manual_seed(int(p["seed"] * 1e6) + key)


def break_glass(p):
    """Break a word into Voronoi shards, once."""
    if "glass" not in p:
        img = p["img"][0]
        height, width = p["height"], p["width"]
        g = random(p, 5)
        side = 0.74 * max(p["x_height"], 62)
        nx, ny = max(3, round(width / side)), max(2, round(height / side))
        r = torch.rand(ny, nx, 2, generator=g)
        sx = (torch.arange(nx)[None] + 0.08 + 0.84 * r[..., 0]) / nx * width
        sy = (torch.arange(ny)[:, None] + 0.08 + 0.84 * r[..., 1]) / ny * height
        seeds = torch.stack((sx.reshape(-1), sy.reshape(-1)), 1).to(DEVICE)
        y, x = torch.meshgrid(pixel_centers(img.shape[0]), pixel_centers(img.shape[1]), indexing="ij")
        near, label = torch.cdist(torch.stack((x, y), -1).view(-1, 2), seeds).topk(2, largest=False)
        label = label[:, 0].view(img.shape)
        chance = torch.rand(len(seeds), 5, generator=g)
        pieces = []
        for k in range(len(seeds)):
            shard = img * (label == k)
            if shard.sum() < 25 * frame.density**2:
                continue
            rows, columns = shard.amax(1).nonzero()[:, 0], shard.amax(0).nonzero()[:, 0]
            a, b, c, d = int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1
            pieces.append((F.pad(shard[a:b, c:d], (1, 1, 1, 1))[None], (c + d) / 2 / frame.density, (a + b) / 2 / frame.density, chance[k].tolist()))
        p["glass"] = dict(label=label, crack=(near[:, 1] - near[:, 0]).view(1, *img.shape), pieces=pieces, jump=(chance[:, :2].to(DEVICE) - 0.5) * 2)
    return p["glass"]


class Ripple(Look):
    """The word seen through moving water."""

    key = "ripple"

    def margins(self, p, q):
        return (2.6 * q["ripple"],) * 4

    def bend(self, p, q, patch):
        x, y, t, x_height = patch.x, patch.y, patch.t, p["x_height"]
        n = sample_noise(self.n1, x / 1500 + p["seed"], y / 900 + t * 0.07)
        phase = y / (0.40 * x_height) + 4.2 * t + 1.3 * n
        patch.x = x + q["ripple"] * (0.85 * torch.sin(phase) + 0.5 * n)
        patch.y = y + 0.55 * q["ripple"] * torch.sin(x / (0.85 * x_height) - 3.1 * t + n)


class Wave(Look):
    """The word as a cloth in the wind, held by its left side."""

    key = "wave"

    def margins(self, p, q):
        return (1.4 * q["wave"],) * 4

    def bend(self, p, q, patch):
        x = patch.x
        patch.y = patch.y - q["wave"] * torch.sin(x / (0.62 * p["x_height"]) - 6.2 * patch.t) * (0.35 + 0.65 * (x / p["width"]).clamp(0, 1))


class Drip(Look):
    """Drops that hang from the lower half of the letters."""

    key = "drip"

    def margins(self, p, q):
        return 0.0, 0.0, 0.0, 90 * p["unit"]

    def bend(self, p, q, patch):
        x, y, s = patch.x, patch.y, p["seed"]
        cut = p["base"] - 0.48 * p["x_height"]
        n = (sample_noise(self.n3, x / 380 + s, torch.full_like(x, s)) * 0.5 + 0.35).clamp(0, 1.6)
        patch.y = torch.where(y > cut, cut + (y - cut) / (1 + q["drip"] * 3.4 * n**2), y)


class Cut(Look):
    """The two halves of the word sliding apart along a cut."""

    key = "cut"

    def margins(self, p, q):
        return (q["cut"],) * 4

    def bend(self, p, q, patch):
        x = patch.x
        patch.x = x + torch.sign(patch.y - p["base"] + p["pivot"] - (x - p["width"] / 2) * 0.16) * q["cut"]


class Open(Look):
    """The word as the two leaves of a door."""

    key = "open"

    def bend(self, p, q, patch):
        x, y, width = patch.x, patch.y, p["width"]
        middle, c, sine = width / 2, math.cos(q["open"]), math.sin(q["open"])
        leaf = torch.where(x < middle, x, width - x) / c
        bottom = p["base"] - p["pivot"]
        patch.y = (y - bottom) * (1 + 0.42 * sine * (leaf / middle).clamp(0, 1)) + bottom
        patch.x = torch.where(leaf > middle, torch.full_like(x, -99.0), torch.where(x < middle, leaf, width - leaf))


class Crack(Look):
    """Cracks that spread from a blow, with the pieces slightly out of place."""

    key = "crack"

    def bend(self, p, q, patch):
        x, y, e = patch.x, patch.y, p["unit"]
        v = break_glass(p)
        label = v["label"][tuple((z * frame.density).long().clamp(0, size - 1) for z, size in zip((y, x), v["label"].shape))]
        patch.fissure = sample_image(v["crack"], x, y, "border")[0]
        patch.x, patch.y = x + v["jump"][:, 0][label] * 2.4 * e * q["crack"], y + v["jump"][:, 1][label] * 2.4 * e * q["crack"]

    def tint(self, p, q, patch):
        width, e, x_height = p["width"], p["unit"], p["x_height"]
        radius = torch.sqrt((patch.x - 0.46 * width) ** 2 + (1.5 * (patch.y - 0.55 * p["height"])) ** 2)
        target = smoothstep_t(0.0, 0.5 * x_height, q["crack"] * (0.62 * width + x_height) - radius)
        patch.a = patch.a * (1 - target * smoothstep_t(4.4 * max(e, 1.25), 2.2 * max(e, 1.25), patch.fissure))


class Claw(Look):
    """Three slashes, incandescent while ``wound`` lasts."""

    key = "claw"

    def spacing(self, p):
        return max(0.72 * p["x_height"], 0.24 * p["width"])

    def bend(self, p, q, patch):
        side = torch.floor((patch.x - p["width"] / 2 + 0.42 * (patch.y - p["base"] + p["pivot"])) / self.spacing(p) + 1.5).clamp(0, 3)
        patch.y = patch.y + (torch.remainder(side, 2) * 2 - 1) * 3.4 * p["unit"] * q["claw"]

    def tint(self, p, q, patch):
        x, y, x_height = patch.x, patch.y, p["x_height"]
        for k in (-1, 0, 1):
            u = min(max(q["claw"] * 1.5 - 0.25 * (k + 1), 0.0), 1.0)
            d = (x - p["width"] / 2 - self.spacing(p) * k + 0.42 * (y - p["base"] + p["pivot"])).abs()
            v = (y / p["height"]).clamp(0, 1)
            thickness = 0.095 * x_height * torch.sqrt((v * (1 - v) * 4).clamp(min=0)) * smoothstep_t(u * 1.1, u * 1.1 - 0.12, v)
            cut = smoothstep_t(thickness + 1, thickness - 1, d)
            heat = torch.exp(-(((d - thickness) / (0.17 * x_height)) ** 2)) * (thickness > 1) * q.get("wound", 0.0)
            patch.a = patch.a * (1 - cut)
            patch.c = mix(patch.c, color(*EMBER_GLOW), heat)


class Shards(Look):
    """The pieces of the word flying apart."""

    key = "shards"

    def margins(self, p, q):
        flight = 95 * p["unit"] * q["shards"]
        return flight, flight, flight, flight + 50 * p["unit"] * q["shards"] ** 2

    def read(self, p, q, patch):
        x, y, rot = patch.ex, patch.ey, patch.rot
        height, width = p["height"], p["width"]
        a, light = torch.zeros_like(x), torch.ones_like(x)
        e, u = p["unit"], q["shards"]
        ox, oy = float(x[0, 0]), float(y[0, 0])
        cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        for piece, px, py, r in break_glass(p)["pieces"]:
            ix, iy = px - 0.44 * width, (py - 0.55 * height) * 1.6
            far = math.hypot(ix, iy) + 0.4 * p["x_height"]
            strength = e * (16 + 60 * r[0]) * u
            gx = (px - width / 2) * q["sx"] + ix / far * strength
            gy = (py - p["base"] + p["pivot"]) * q["sy"] + iy / far * strength + 34 * e * (0.4 + r[1]) * u * u
            gx, gy = gx * cr - gy * sr, gx * sr + gy * cr
            tilt = math.radians(rot + (r[2] - 0.5) * 85 * u)
            tumble = (r[3] - 0.5) * 2.5 * u
            cv = max(abs(math.cos(tumble)), 0.08)
            hh, ww = (size / frame.density for size in piece.shape[-2:])
            radius = math.hypot(hh, ww) / 2 * max(q["sx"], q["sy"]) + 2
            c0, c1 = max(0, int((gx - ox - radius) * frame.density)), min(x.shape[1], int((gx - ox + radius) * frame.density) + 1)
            f0, f1 = max(0, int((gy - oy - radius) * frame.density)), min(x.shape[0], int((gy - oy + radius) * frame.density) + 1)
            if c1 - c0 < 1 or f1 - f0 < 1:
                continue
            region = slice(f0, f1), slice(c0, c1)
            dx, dy = x[region] - gx, y[region] - gy
            cg, sg = math.cos(tilt), math.sin(tilt)
            v = sample_image(piece, (dx * cg + dy * sg) / q["sx"] / cv + ww / 2, (dy * cg - dx * sg) / q["sy"] + hh / 2)[0]
            glint = 1 + 1.3 * max(0.0, math.sin(tumble * 2.2 + r[4] * 6.3)) * min(u * 2.5, 1.0) - 0.35 * (1 - cv)
            light[region] = torch.where(v > a[region], glint, light[region])
            a[region] = torch.maximum(a[region], v)
        patch.a, patch.c = a, patch.c * light


class Smear(Look):
    """Wet ink dragged to the right."""

    key = "smear"

    def margins(self, p, q):
        return 0.0, 170 * p["unit"] * q["smear"], 0.0, 0.0

    def read(self, p, q, patch):
        x, y, img, u = patch.x, patch.y, p["img"], q["smear"]
        length = 165 * p["unit"] * u * (0.22 + 0.78 * (0.5 + 0.42 * sample_noise(self.n3, torch.full_like(x, p["seed"]), y / 210)).clamp(0, 1))
        steps = round(56 * max(1.0, frame.density))
        streak = sum((1 - j / steps) ** 1.5 * sample_image(img, x - length * j / steps, y)[0] for j in range(steps)) * 2.5 / steps
        patch.a = torch.maximum(sample_image(img, x, y)[0] * (1 - 0.62 * u), streak * u * 1.15)


class Threads(Look):
    """The word unravelling from its right side."""

    key = "threads"

    def margins(self, p, q):
        return 0.0, 1.3 * p["width"], 0.0, 0.0

    def read(self, p, q, patch):
        x, y, u = patch.x, patch.y, q["threads"]
        width, x_height = p["width"], p["x_height"]
        border = width * (1 - 1.05 * u)
        outside = ((x - border) / width).clamp(min=0)
        y = y + 11 * p["unit"] * u * outside * torch.sin(x / (1.5 * x_height) + 2.0)
        strand = y / (0.066 * x_height)
        row = torch.floor(strand)
        r = torch.frac(torch.sin(row * 12.9898 + p["seed"] * 78.2) * 43758.5).abs()
        a = sample_image(p["img"], torch.where(x > border, border + (x - border) / (1 + (1.0 + 6.5 * r) * min(1.0, 1.6 * u)), x), y)[0]
        loose = smoothstep_t(0.0, 0.10, outside) * min(1.0, u * 2.2)
        patch.a = a * (1 - loose * smoothstep_t(0.16, 0.34, (torch.frac(strand) - 0.5).abs())) * (1 - smoothstep_t(0.10, 0.55 + 0.75 * r, outside))


class Hide(Look):
    """The word going down behind its line."""

    key = "hide"

    def read(self, p, q, patch):
        low = q["hide"] * 0.80 * p["x_height"]
        patch.a = sample_image(p["img"], patch.x, patch.y - low)[0] * smoothstep_t(p["base"] + 3, p["base"] - 2, patch.y)


class Bars(Look):
    """Bars that come down over the word."""

    key = "bars"

    def tint(self, p, q, patch):
        x, x_height = patch.x, p["x_height"]
        cell = x / (0.92 * x_height) + 0.25
        inside = ((x > -0.10 * x_height) & (x < p["width"] + 0.10 * x_height)).float()
        falls = smoothstep_t(0.0, -14.0, patch.y - (p["height"] + 20) * q["bars"] * 1.05) * inside
        d = (torch.frac(cell.clamp(min=0)) - 0.5).abs() * 0.92 * x_height
        gap, bar = smoothstep_t(0.135 * x_height, 0.105 * x_height, d), smoothstep_t(0.070 * x_height, 0.045 * x_height, d)
        patch.a = torch.maximum(patch.a * (1 - falls * gap), 0.60 * bar * falls)


class Write(Look):
    """The word written up to a fraction of its width."""

    key, neutral, plain = "write", 9.0, True

    def active(self, q):
        return q["write"] < 1.12

    def tint(self, p, q, patch):
        tip = -0.35 * p["x_height"] + (p["width"] + 0.9 * p["x_height"]) * q["write"]
        patch.a = patch.a * smoothstep_t(tip + 10, tip - 26, patch.x - 0.22 * (patch.y - p["base"] + p["pivot"]))


class Burn(Look):
    """Fire that eats the word and leaves an incandescent border."""

    key = "burn"

    def tint(self, p, q, patch):
        n = sample_noise(self.n3, patch.x / 520 + p["seed"], patch.y / 520) * 0.30 + 0.5
        f = q["burn"] * 1.30 - 0.12
        patch.a = patch.a * smoothstep_t(f - 0.03, f + 0.03, n)
        c = patch.c * (1 - 0.60 * smoothstep_t(0.26, 0.08, n - f))
        patch.c = mix(c, color(*EMBER_GLOW), torch.exp(-(((n - f - 0.03) / 0.05) ** 2)))


class Hollow(Look):
    """The inside of the letters draining like a liquid."""

    key = "hollow"

    def tint(self, p, q, patch):
        a, e, x_height = patch.a, p["unit"], p["x_height"]
        interior = smoothstep_t(0.70, 0.95, gaussian_blur(a[None], 1.9 * math.sqrt(e), 1.9 * math.sqrt(e))[0])
        level = (p["height"] + 30) * q["hollow"] - 15
        patch.a = a * (1 - 0.94 * interior * smoothstep_t(level + 5, level - 5, patch.y - 0.05 * x_height * torch.sin(patch.x / (0.5 * x_height) + 7 * patch.t)))


class Freeze(Look):
    """Ice crystals that grow over the word from top to bottom."""

    key = "freeze"

    def tint(self, p, q, patch):
        a, y, e, u = patch.a, patch.y, p["unit"], q["freeze"]
        crystal = 1 - sample_noise(self.n3, patch.x / 210 + p["seed"], y / 210).abs().clamp(max=1)
        halo = gaussian_blur(a[None], 5 * e, 5 * e)[0]
        patch.a = torch.maximum(a, 0.62 * smoothstep_t(1.02 - 0.72 * u, 1.18 - 0.72 * u, halo + 0.55 * crystal) * u * (halo > 0.02))
        patch.c = mix(patch.c, color(*FROST) * (0.62 + 0.75 * crystal**3), u * smoothstep_t(1.1 - 1.1 * u, 1.4 - 1.1 * u, y / p["height"] + 0.35 * crystal))


class Ember(Look):
    """Embers that breathe inside the letters."""

    key = "ember"

    def tint(self, p, q, patch):
        s, t = p["seed"], patch.t
        n = sample_noise(self.n3, patch.x / 430 + s, patch.y / 430 - t * 0.06) + 0.7 * math.sin(t * 3.4 + 6 * s)
        patch.c = mix(patch.c, mix(color(0.34, 0.07, 0.03), color(*EMBER_GLOW) * 0.85, smoothstep_t(-0.9, 1.5, n)), q["ember"])


class Strike(Look):
    """A brush stroke that crosses out the word."""

    key = "strike"

    def tint(self, p, q, patch):
        x, y, a, s = patch.x, patch.y, patch.a, p["seed"]
        width, x_height = p["width"], p["x_height"]
        begin, finish = -0.30 * x_height, width + 0.24 * x_height
        tip = mix(begin, finish, q["strike"])
        axis = p["base"] - 0.44 * x_height - 0.05 * (x - width / 2) + 0.05 * x_height * sample_noise(self.n1, x / 900 + s, torch.full_like(x, s))
        v = ((x - begin) / (finish - begin)).clamp(0, 1)
        thickness = 0.080 * x_height * (0.72 + 0.28 * sample_noise(self.n3, x / 700, torch.full_like(x, 0.3 + s))).clamp(0.45, 1.3) * (1 - 0.55 * v**3)
        present = smoothstep_t(begin, begin + 8, x) * smoothstep_t(tip + 3, tip - 5, x)
        dry = 1 - 0.65 * smoothstep_t(0.35, 1.0, v) * smoothstep_t(0.1, 1.2, sample_noise(self.n3, x / 1500, y / 95 + s))
        d = (y - axis).abs()
        stroke = smoothstep_t(thickness + 1.2, thickness - 1.2, d) * present * dry
        a = a * (1 - smoothstep_t(thickness + 0.07 * x_height, thickness, d) * present) * (1 - 0.28 * q["strike"])
        patch.c = mix(patch.c, color(*STRIKE_INK), (stroke / (stroke + a + 1e-4)).clamp(0, 1))
        patch.a = torch.maximum(a, stroke)


class Shine(Look):
    """A gleam that crosses the word, at a fraction of its width."""

    key, neutral = "shine", None

    def active(self, q):
        return q["shine"] is not None

    def tint(self, p, q, patch):
        width = p["width"]
        band = (patch.x + 0.35 * (patch.y - p["base"])) / width - q["shine"]
        patch.c = patch.c * (1 + 2.6 * torch.exp(-((band * width / (0.62 * p["x_height"])) ** 2)) + 0.35 * smoothstep_t(0.0, -0.5, band) * smoothstep(1.4, 1.0, q["shine"]))


class Dust(Look):
    """The word turning, from left to right, into dust that the wind carries away."""

    key = "dust"

    def __init__(self, n1, n3):
        super().__init__(n1, n3)
        self.scatter_dust, = load("dust", "dust")

    def margins(self, p, q):
        return 40, 400 * math.sqrt(p["unit"]), 130 * p["unit"], 60 * p["unit"]

    def order(self, p, x, y):
        """Order in which the points of a word dissolve."""
        n = sample_noise(self.n3, x / 620 + p["seed"], y / 620)
        return 0.60 * x / p["width"] + 0.40 * (0.5 + 0.25 * n).clamp(0, 1)

    def points(self, p):
        """Points of ink that become dust."""
        if "points" not in p:
            ys, xs = (p["img"][0] > 0.5).nonzero().unbind(1)
            g = random(p, 3)
            n = min(len(xs), 9000)
            k = torch.randperm(len(xs), generator=g)[:n].to(DEVICE)
            r = torch.rand(4, n, generator=g).to(DEVICE)
            x, y = (xs[k] + r[0]) / frame.density, (ys[k] + r[1]) / frame.density
            p["points"] = (x, y, self.order(p, x[None], y[None])[0], r[2], r[3], len(xs) / n / frame.density**2)
        return p["points"]

    def tint(self, p, q, patch):
        f = q["dust"] * 1.62 - 0.06
        patch.a = torch.maximum(patch.a * smoothstep_t(f - 0.012, f + 0.012, self.order(p, patch.x, patch.y)), self.fly(p, q, patch))

    def fly(self, p, q, patch):
        """Draw the dust that is in the air."""
        x, y, rot = patch.ex, patch.ey, patch.rot
        px, py, order, r1, r2, weight = self.points(p)
        k = ((q["dust"] * 1.62 - 0.06 - order) / 0.55).clamp(min=0)
        alive = (k > 0) & (k < 1)
        canvas = torch.zeros_like(x)
        if not bool(alive.any()):
            return canvas
        px, py, k, r1, r2 = px[alive], py[alive], k[alive], r1[alive], r2[alive]
        e = math.sqrt(p["unit"])
        t1 = sample_noise(self.n1, (px / 340 + 0.5 * k)[None], (py / 340 + p["seed"])[None])[0]
        t2 = sample_noise(self.n1, (px / 340 + 0.37)[None], (py / 340 - 0.5 * k)[None])[0]
        gx = (px - p["width"] / 2) * q["sx"] + e * k**1.35 * (120 + 210 * r1 + 46 * t1)
        gy = (py - p["base"] + p["pivot"]) * q["sy"] + e * (k**1.5 * (-70 * r2 - 18) + k * 44 * t2)
        cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        gx, gy = gx * cr - gy * sr, gx * sr + gy * cr
        points = torch.stack((gx - x[0, 0] + 0.5 / frame.density, gy - y[0, 0] + 0.5 / frame.density, (1 - k) ** 1.4 * min(weight, 2.6) * (0.55 + 0.9 * r2)))
        self.scatter_dust.scatter(len(px), canvas, points, len(px), *canvas.shape)
        return gaussian_blur(canvas[None], 0.55, 0.55)[0].clamp(max=1)


class Stain(Look):
    """Ink that spreads through paper."""

    key = "stain"

    def finish(self, p, q, patch):
        a, u = patch.a, q["stain"]
        n = sample_noise(self.n3, patch.x / 300 + p["seed"], patch.y / 300)
        halo = gaussian_blur(a[None], 13 * p["unit"], 13 * p["unit"])[0] * (1 + 0.45 * n)
        patch.a = torch.maximum(a, 0.80 * smoothstep_t(0.60 - 0.46 * u, 0.74 - 0.46 * u, halo) * u)


LOOKS = (
    Ripple, Wave, Drip, Cut, Open, Crack, Claw, Shards, Smear, Threads, Hide, Bars, Write, Burn, Hollow, Freeze, Ember, Strike, Shine, Dust, Stain,
)
