"""Drawing of one word: every deformation, texture and way of breaking apart."""

import math

import torch
import torch.nn.functional as F

from ..geometry import frame
from .core import color, DEVICE, gaussian_blur, mix, pixel_centers, sample_image, sample_noise, smoothstep, smoothstep_t
from .kernels import load

LENS = 1300.0
NEUTRAL = dict(
    dx=0.0, dy=0.0, sx=1.0, sy=1.0, rot=0.0, skew=0.0, blur=0.0, blur_x=0.0, alpha=1.0, mirror_alpha=1.0, light=1.0, write=9.0,
    drip=0.0, cut=0.0, shards=0.0, burn=0.0, stain=0.0, ripple=0.0, wave=0.0, shine=None, hollow=0.0, dust=0.0, threads=0.0, hide=0.0,
    claw=0.0, wound=0.0, turn=None, freeze=0.0, strike=0.0, open=0.0, smear=0.0, ember=0.0, crack=0.0, bars=0.0,
)

SPECIAL = (
    "turn", "ripple", "wave", "drip", "cut", "open", "crack", "claw", "smear", "threads", "hide", "bars", "burn", "hollow", "freeze", "ember", "strike", "shards", "dust", "stain",
)


class WordShapes:
    """Turn the state of a word into pixels.

    The state is a copy of ``NEUTRAL`` in which entrances, effects and exits have changed some values.
    """

    def __init__(self, fine_noise, soft_noise):
        self.n3, self.n1 = fine_noise, soft_noise
        self.letter, self.paint_kernel, self.scatter_dust = load("words", "letter", "paint", "dust")
        self.ember_glow = color(2.6, 0.80, 0.16)
        self.frost = color(0.86, 1.10, 1.30)
        self.strike_ink = color(1.25, 0.34, 0.10)

    def random(self, p, key):
        return torch.Generator().manual_seed(int(p["seed"] * 1e6) + key)

    def order(self, p, x, y):
        """Order in which the points of a word dissolve."""
        n = sample_noise(self.n3, x / 620 + p["seed"], y / 620)
        return 0.60 * x / p["width"] + 0.40 * (0.5 + 0.25 * n).clamp(0, 1)

    def points(self, p):
        """Points of ink that become dust."""
        if "points" not in p:
            ys, xs = (p["img"][0] > 0.5).nonzero().unbind(1)
            g = self.random(p, 3)
            n = min(len(xs), 9000)
            k = torch.randperm(len(xs), generator=g)[:n].to(DEVICE)
            r = torch.rand(4, n, generator=g).to(DEVICE)
            x, y = (xs[k] + r[0]) / frame.density, (ys[k] + r[1]) / frame.density
            p["points"] = (x, y, self.order(p, x[None], y[None])[0], r[2], r[3], len(xs) / n / frame.density**2)
        return p["points"]

    def glass(self, p):
        """Break a word into Voronoi shards, once."""
        if "glass" not in p:
            img = p["img"][0]
            height, width = p["height"], p["width"]
            g = self.random(p, 5)
            side = 0.74 * max(p["x_height"], 62)
            nx, ny = max(3, round(width / side)), max(2, round(height / side))
            r = torch.rand(ny, nx, 2, generator=g)
            sx = (torch.arange(nx)[None] + 0.08 + 0.84 * r[..., 0]) / nx * width
            sy = (torch.arange(ny)[:, None] + 0.08 + 0.84 * r[..., 1]) / ny * height
            seeds = torch.stack((sx.reshape(-1), sy.reshape(-1)), 1).to(DEVICE)
            y, x = torch.meshgrid(pixel_centers(img.shape[0]), pixel_centers(img.shape[1]), indexing="ij")
            near, label = torch.cdist(torch.stack((x, y), -1).view(-1, 2), seeds).topk(2, largest=False)
            label = label[:, 0].view(img.shape)
            random = torch.rand(len(seeds), 5, generator=g)
            pieces = []
            for k in range(len(seeds)):
                shard = img * (label == k)
                if shard.sum() < 25 * frame.density**2:
                    continue
                rows, columns = shard.amax(1).nonzero()[:, 0], shard.amax(0).nonzero()[:, 0]
                a, b, c, d = int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1
                pieces.append((F.pad(shard[a:b, c:d], (1, 1, 1, 1))[None], (c + d) / 2 / frame.density, (a + b) / 2 / frame.density, random[k].tolist()))
            p["glass"] = dict(label=label, crack=(near[:, 1] - near[:, 0]).view(1, *img.shape), pieces=pieces, jump=(random[:, :2].to(DEVICE) - 0.5) * 2)
        return p["glass"]

    def burst(self, p, q, x, y, rot):
        """Draw the shards flying apart."""
        height, width = p["height"], p["width"]
        a, light = torch.zeros_like(x), torch.ones_like(x)
        e, u = p["unit"], q["shards"]
        ox, oy = float(x[0, 0]), float(y[0, 0])
        cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        for piece, px, py, r in p["glass"]["pieces"]:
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
        return a, light

    def fly(self, p, q, x, y, rot):
        """Draw the dust carried by the wind."""
        px, py, order, r1, r2, weight = self.points(p)
        height, width = p["height"], p["width"]
        k = ((q["dust"] * 1.62 - 0.06 - order) / 0.55).clamp(min=0)
        alive = (k > 0) & (k < 1)
        canvas = torch.zeros_like(x)
        if not bool(alive.any()):
            return canvas
        px, py, k, r1, r2 = px[alive], py[alive], k[alive], r1[alive], r2[alive]
        e = math.sqrt(p["unit"])
        t1 = sample_noise(self.n1, (px / 340 + 0.5 * k)[None], (py / 340 + p["seed"])[None])[0]
        t2 = sample_noise(self.n1, (px / 340 + 0.37)[None], (py / 340 - 0.5 * k)[None])[0]
        gx = (px - width / 2) * q["sx"] + e * k**1.35 * (120 + 210 * r1 + 46 * t1)
        gy = (py - p["base"] + p["pivot"]) * q["sy"] + e * (k**1.5 * (-70 * r2 - 18) + k * 44 * t2)
        cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        gx, gy = gx * cr - gy * sr, gx * sr + gy * cr
        points = torch.stack((gx - x[0, 0] + 0.5 / frame.density, gy - y[0, 0] + 0.5 / frame.density, (1 - k) ** 1.4 * min(weight, 2.6) * (0.55 + 0.9 * r2)))
        self.scatter_dust.scatter(len(px), canvas, points, len(px), *canvas.shape)
        return gaussian_blur(canvas[None], 0.55, 0.55)[0].clamp(max=1)

    def bounds(self, p, q, blur, rot):
        """Centre of a word and region of the frame, in pixels, that it can touch in its current state."""
        height, width = p["height"], p["width"]
        e = p["unit"]
        cx, cy = p["cx"] + q["dx"], p["y"] - p["pivot"] + q["dy"]
        margin = 36 + 3 * blur + 2.6 * q["blur_x"] + abs(q["skew"]) * height * 0.7 + abs(rot) * width / 105 + 2.6 * q["ripple"] + 1.4 * q["wave"] + q["cut"]
        left = right = up = low = margin
        if q["shards"]:
            flight = 95 * e * q["shards"]
            left, right, up, low = left + flight, right + flight, up + flight, low + flight + 50 * e * q["shards"] ** 2
        if q["dust"]:
            left, right, up, low = left + 40, right + 400 * math.sqrt(e), up + 130 * e, low + 60 * e
        if q["turn"]:
            left, right, up, low = left + 0.25 * width, right + 0.25 * width, up + 0.25 * height, low + 0.25 * height
        right += 1.3 * width * bool(q["threads"]) + 170 * e * q["smear"]
        low += 90 * e * bool(q["drip"])
        s = frame.density
        x0, x1 = max(0, int((cx - width / 2 * q["sx"] - left) * s)), min(frame.width, int((cx + width / 2 * q["sx"] + right) * s) + 1)
        y0 = max(0, int((cy - (p["base"] - p["pivot"]) * q["sy"] - up) * s))
        y1 = min(frame.waterline, int((cy + (height - p["base"] + p["pivot"]) * q["sy"] + low) * s) + 1)
        return cx, cy, x0, x1, y0, y1

    def spin(self, x, y, turn):
        """Undo a rotation in perspective around the vertical or the horizontal axis."""
        axis, angle = turn
        if axis == "x":
            y, x = self.spin(y, x, ("y", angle))
            return x, y
        c, s = math.cos(angle), math.sin(angle)
        c = math.copysign(max(abs(c), 0.02), c)
        plane = x * LENS / (LENS * c - x * s)
        return plane, y * (LENS + plane * s) / LENS

    def claw_spacing(self, p):
        return max(0.72 * p["x_height"], 0.24 * p["width"])

    def deform(self, p, q, x, y, t):
        """Move the sampling points of the effects that bend the word."""
        height, width = p["height"], p["width"]
        e, x_height, s = p["unit"], p["x_height"], p["seed"]
        if q["ripple"]:
            n = sample_noise(self.n1, x / 1500 + s, y / 900 + t * 0.07)
            phase = y / (0.40 * x_height) + 4.2 * t + 1.3 * n
            x, y = x + q["ripple"] * (0.85 * torch.sin(phase) + 0.5 * n), y + 0.55 * q["ripple"] * torch.sin(x / (0.85 * x_height) - 3.1 * t + n)
        if q["wave"]:
            y = y - q["wave"] * torch.sin(x / (0.62 * x_height) - 6.2 * t) * (0.35 + 0.65 * (x / width).clamp(0, 1))
        if q["drip"]:
            cut = p["base"] - 0.48 * x_height
            n = (sample_noise(self.n3, x / 380 + s, torch.full_like(x, s)) * 0.5 + 0.35).clamp(0, 1.6)
            y = torch.where(y > cut, cut + (y - cut) / (1 + q["drip"] * 3.4 * n**2), y)
        if q["cut"]:
            x = x + torch.sign(y - p["base"] + p["pivot"] - (x - width / 2) * 0.16) * q["cut"]
        if q["open"]:
            middle, c, sine = width / 2, math.cos(q["open"]), math.sin(q["open"])
            leaf = torch.where(x < middle, x, width - x) / c
            bottom = p["base"] - p["pivot"]
            y = (y - bottom) * (1 + 0.42 * sine * (leaf / middle).clamp(0, 1)) + bottom
            x = torch.where(leaf > middle, torch.full_like(x, -99.0), torch.where(x < middle, leaf, width - leaf))
        if q["crack"]:
            v = self.glass(p)
            label = v["label"][tuple((z * frame.density).long().clamp(0, size - 1) for z, size in zip((y, x), v["label"].shape))]
            q["fissure"] = sample_image(v["crack"], x, y, "border")[0]
            x, y = x + v["jump"][:, 0][label] * 2.4 * e * q["crack"], y + v["jump"][:, 1][label] * 2.4 * e * q["crack"]
        if q["claw"]:
            side = torch.floor((x - width / 2 + 0.42 * (y - p["base"] + p["pivot"])) / self.claw_spacing(p) + 1.5).clamp(0, 3)
            y = y + (torch.remainder(side, 2) * 2 - 1) * 3.4 * e * q["claw"]
        return x, y

    def sample(self, p, q, x, y):
        """Read the ink of the word, smeared, unravelled or hidden."""
        img = p["img"]
        width, e, x_height = p["width"], p["unit"], p["x_height"]
        if q["smear"]:
            u = q["smear"]
            length = 165 * e * u * (0.22 + 0.78 * (0.5 + 0.42 * sample_noise(self.n3, torch.full_like(x, p["seed"]), y / 210)).clamp(0, 1))
            steps = round(56 * max(1.0, frame.density))
            streak = sum((1 - j / steps) ** 1.5 * sample_image(img, x - length * j / steps, y)[0] for j in range(steps)) * 2.5 / steps
            return torch.maximum(sample_image(img, x, y)[0] * (1 - 0.62 * u), streak * u * 1.15)
        if q["threads"]:
            u = q["threads"]
            border = width * (1 - 1.05 * u)
            outside = ((x - border) / width).clamp(min=0)
            y = y + 11 * e * u * outside * torch.sin(x / (1.5 * x_height) + 2.0)
            strand = y / (0.066 * x_height)
            row = torch.floor(strand)
            r = torch.frac(torch.sin(row * 12.9898 + p["seed"] * 78.2) * 43758.5).abs()
            a = sample_image(img, torch.where(x > border, border + (x - border) / (1 + (1.0 + 6.5 * r) * min(1.0, 1.6 * u)), x), y)[0]
            loose = smoothstep_t(0.0, 0.10, outside) * min(1.0, u * 2.2)
            return a * (1 - loose * smoothstep_t(0.16, 0.34, (torch.frac(strand) - 0.5).abs())) * (1 - smoothstep_t(0.10, 0.55 + 0.75 * r, outside))
        if q["hide"]:
            low = q["hide"] * 0.80 * x_height
            return sample_image(img, x, y - low)[0] * smoothstep_t(p["base"] + 3, p["base"] - 2, y)
        return sample_image(img, x, y)[0]

    def shade(self, p, q, a, c, x, y, t):
        """Apply the effects that change the ink or its colour."""
        height, width = p["height"], p["width"]
        e, x_height, s = p["unit"], p["x_height"], p["seed"]
        if q["crack"]:
            radius = torch.sqrt((x - 0.46 * width) ** 2 + (1.5 * (y - 0.55 * height)) ** 2)
            target = smoothstep_t(0.0, 0.5 * x_height, q["crack"] * (0.62 * width + x_height) - radius)
            a = a * (1 - target * smoothstep_t(4.4 * max(e, 1.25), 2.2 * max(e, 1.25), q["fissure"]))
        if q["claw"]:
            for k in (-1, 0, 1):
                u = min(max(q["claw"] * 1.5 - 0.25 * (k + 1), 0.0), 1.0)
                d = (x - width / 2 - self.claw_spacing(p) * k + 0.42 * (y - p["base"] + p["pivot"])).abs()
                v = (y / height).clamp(0, 1)
                thickness = 0.095 * x_height * torch.sqrt((v * (1 - v) * 4).clamp(min=0)) * smoothstep_t(u * 1.1, u * 1.1 - 0.12, v)
                cut = smoothstep_t(thickness + 1, thickness - 1, d)
                heat = torch.exp(-(((d - thickness) / (0.17 * x_height)) ** 2)) * (thickness > 1) * q["wound"]
                a = a * (1 - cut)
                c = mix(c, self.ember_glow, heat)
        if q["bars"]:
            cell = x / (0.92 * x_height) + 0.25
            inside = ((x > -0.10 * x_height) & (x < width + 0.10 * x_height)).float()
            falls = smoothstep_t(0.0, -14.0, y - (height + 20) * q["bars"] * 1.05) * inside
            d = (torch.frac(cell.clamp(min=0)) - 0.5).abs() * 0.92 * x_height
            gap, bar = smoothstep_t(0.135 * x_height, 0.105 * x_height, d), smoothstep_t(0.070 * x_height, 0.045 * x_height, d)
            a = torch.maximum(a * (1 - falls * gap), 0.60 * bar * falls)
        if q["write"] < 1.12:
            tip = -0.35 * x_height + (width + 0.9 * x_height) * q["write"]
            a = a * smoothstep_t(tip + 10, tip - 26, x - 0.22 * (y - p["base"] + p["pivot"]))
        if q["burn"]:
            n = sample_noise(self.n3, x / 520 + s, y / 520) * 0.30 + 0.5
            f = q["burn"] * 1.30 - 0.12
            a = a * smoothstep_t(f - 0.03, f + 0.03, n)
            c = c * (1 - 0.60 * smoothstep_t(0.26, 0.08, n - f))
            c = mix(c, self.ember_glow, torch.exp(-(((n - f - 0.03) / 0.05) ** 2)))
        if q["hollow"]:
            interior = smoothstep_t(0.70, 0.95, gaussian_blur(a[None], 1.9 * math.sqrt(e), 1.9 * math.sqrt(e))[0])
            level = (height + 30) * q["hollow"] - 15
            a = a * (1 - 0.94 * interior * smoothstep_t(level + 5, level - 5, y - 0.05 * x_height * torch.sin(x / (0.5 * x_height) + 7 * t)))
        if q["freeze"]:
            u = q["freeze"]
            crystal = 1 - sample_noise(self.n3, x / 210 + s, y / 210).abs().clamp(max=1)
            halo = gaussian_blur(a[None], 5 * e, 5 * e)[0]
            a = torch.maximum(a, 0.62 * smoothstep_t(1.02 - 0.72 * u, 1.18 - 0.72 * u, halo + 0.55 * crystal) * u * (halo > 0.02))
            c = mix(c, self.frost * (0.62 + 0.75 * crystal**3), u * smoothstep_t(1.1 - 1.1 * u, 1.4 - 1.1 * u, y / height + 0.35 * crystal))
        if q["ember"]:
            n = sample_noise(self.n3, x / 430 + s, y / 430 - t * 0.06) + 0.7 * math.sin(t * 3.4 + 6 * s)
            c = mix(c, mix(color(0.34, 0.07, 0.03), self.ember_glow * 0.85, smoothstep_t(-0.9, 1.5, n)), q["ember"])
        if q["strike"]:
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
            c = mix(c, self.strike_ink, (stroke / (stroke + a + 1e-4)).clamp(0, 1))
            a = torch.maximum(a, stroke)
        if q["shine"] is not None:
            band = (x + 0.35 * (y - p["base"])) / width - q["shine"]
            c = c * (1 + 2.6 * torch.exp(-((band * width / (0.62 * x_height)) ** 2)) + 0.35 * smoothstep_t(0.0, -0.5, band) * smoothstep(1.4, 1.0, q["shine"]))
        return a, c

    def plain(self, p, q, rot, cx, cy, x0, y0, columns, rows):
        """Draw a word that only moves, turns, stretches or is being written."""
        g = math.radians(rot)
        tip = -0.35 * p["x_height"] + (p["width"] + 0.9 * p["x_height"]) * q["write"] if q["write"] < 1.12 else 1e5
        a = torch.empty(rows, columns, device=DEVICE)
        self.letter(
            rows, columns, a, p["img"], *p["img"].shape[1:], rows, columns, y0, x0, float(cx), float(cy), math.cos(g), math.sin(g),
            float(q["skew"]), float(q["sx"]), float(q["sy"]), p["width"] / 2, float(p["base"] - p["pivot"]), float(tip),
        )
        return a

    def soften(self, q, a, blur):
        """Blur a word that is out of focus or moving fast."""
        if blur > 0.3 or q["blur_x"] > 0.5:
            return gaussian_blur(a[None], max(math.hypot(blur, q["blur_x"]), 0.2), max(blur, 0.2))[0] * (1 + 0.03 * blur + 0.012 * q["blur_x"])
        return a

    def paint(self, layers, drawing, alpha, mirror_alpha):
        """Composite a word over the layer of the words and over the layer of their reflection."""
        (rows, columns), a, c = drawing
        self.paint_kernel(*a.shape, layers, a.contiguous(), c.contiguous(), int(c.shape[-1] > 1), *a.shape, rows.start, columns.start, *layers.shape[2:], float(alpha), float(mirror_alpha))

    def trace(self, p, q, t):
        """Return the region, the opacity and the colour of a word, or ``None`` when it is off screen."""
        blur, rot = q["blur"] * (0.6 + 0.4 * p["unit"]), q["rot"] + p["tilt"]
        q = {**q, "sx": max(q["sx"], 0.05), "sy": max(q["sy"], 0.05)}
        if q["shards"]:
            self.glass(p)
        cx, cy, x0, x1, y0, y1 = self.bounds(p, q, blur, rot)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        region = slice(y0, y1), slice(x0, x1)
        if not any(q[key] for key in SPECIAL) and q["shine"] is None:
            a = self.plain(p, q, rot, cx, cy, x0, y0, x1 - x0, y1 - y0)
            return region, self.soften(q, a, blur), q["color"] * q["light"]
        ey, ex = torch.meshgrid(pixel_centers(y1 - y0, y0) - cy, pixel_centers(x1 - x0, x0) - cx, indexing="ij")
        x, y, c = ex, ey, q["color"] * q["light"]
        if rot:
            g = math.radians(rot)
            x, y = x * math.cos(g) + y * math.sin(g), y * math.cos(g) - x * math.sin(g)
        if q["turn"]:
            x, y = self.spin(x, y, q["turn"])
            c = c * (0.40 + 0.60 * abs(math.cos(q["turn"][1])))
        x = (x + q["skew"] * y) / q["sx"] + p["width"] / 2
        y = y / q["sy"] + p["base"] - p["pivot"]
        x, y = self.deform(p, q, x, y, t)
        if q["shards"]:
            a, light = self.burst(p, q, ex, ey, rot)
            c = c * light
        else:
            a = self.sample(p, q, x, y)
        a, c = self.shade(p, q, a, c, x, y, t)
        if q["dust"]:
            f = q["dust"] * 1.62 - 0.06
            a = torch.maximum(a * smoothstep_t(f - 0.012, f + 0.012, self.order(p, x, y)), self.fly(p, q, ex, ey, rot))
        a = self.soften(q, a, blur)
        if q["stain"]:
            u = q["stain"]
            n = sample_noise(self.n3, x / 300 + p["seed"], y / 300)
            halo = gaussian_blur(a[None], 13 * p["unit"], 13 * p["unit"])[0] * (1 + 0.45 * n)
            a = torch.maximum(a, 0.80 * smoothstep_t(0.60 - 0.46 * u, 0.74 - 0.46 * u, halo) * u)
        return region, a, c
