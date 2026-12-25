"""The complete picture: composes the sky, the eclipse, the words, the water and the lens."""

import math
from importlib.resources import files

import numpy as np
import torch
import torch.nn.functional as F

from .water import Water
from ..geometry import CX, DISC_RADIUS, FOCAL, frame, H, TICKS, W, WATERLINE
from .core import (
    Camera,
    color,
    DEVICE,
    direction,
    downsample,
    gaussian_blur,
    keyframes,
    lightning_bolt,
    mix,
    noise,
    pixel_centers,
    read_png,
    sample_image,
    sample_noise,
    smoothstep,
    smoothstep_t,
    splat,
    three_way,
    upsample,
)
from .sky import Sky
from .eclipse import Eclipse
from .lyrics import Lyrics

REEDS = files("lyricly") / "assets" / "reeds"


class Scene:
    """Everything on screen, drawn one frame at a time."""

    def __init__(self, project, verses, timeline):
        self.timeline, self.curves = timeline, timeline.curves
        self.n1, self.n2, self.n3 = noise(3), noise(11), noise(29, exponent=1.42)
        self.lyrics = Lyrics(project, verses, self.n3, self.n1)
        self.sky = Sky(self.n1, self.n3)
        self.eclipse = Eclipse(self.n1, self.n2, self.n3)
        self.water = Water(self.n1, self.n3)
        self.features = dict(np.load(project.require(project.features, "analyze")))
        for key, smallest in (("kick", 0.55), ("snare", 0.60)):
            self.features[key] = self.level_hits(self.features[key], smallest)
        n = int(timeline.duration * TICKS) + 40
        self.kick = self.envelope(self.features["kick"], n, 0.30)
        self.snare = self.envelope(self.features["snare"], n, 0.22)
        self.jolt = np.maximum(self.envelope(self.features["kick"], n, 0.20), 0.6 * self.envelope(self.features["snare"], n, 0.16))
        v = np.array([keyframes(self.curves["wind"], k / TICKS) for k in range(n)])
        self.drift = 166500 + np.cumsum(18 + 60 * v**1.5) / TICKS
        self.wind_phases = np.cumsum(0.82 * (1 + 1.5 * v / 3.7)) / TICKS
        self.angles = np.array([timeline.tilt_at(k / TICKS) for k in range(n)])
        self.still_camera = Camera(0.0)
        self.flow = np.cumsum([0.55 + 1.05 * keyframes(self.curves["fire"], k / TICKS) for k in range(n)]) / TICKS
        self.blackouts = [(p["start"], v["end"]) for v in verses for p in v["words"] if p["effect"] == "blackout"]
        self.prepare_landscape()
        self.prepare_foreground()

    def level_hits(self, hits, smallest):
        """Even out drum hits against their neighbours and drop the weak ones."""
        output = []
        for t0, f0 in hits:
            near = hits[np.abs(hits[:, 0] - t0) < 6, 1]
            f = (f0 / np.percentile(near, 85)) ** 0.7
            if f > smallest:
                output.append((t0, min(f, 1.25)))
        return np.array(output).reshape(-1, 2)

    def envelope(self, hits, n, decay):
        """Turn hits into a curve that jumps and decays."""
        y = np.zeros(n)
        for t0, f0 in hits:
            k = np.arange(int(t0 * TICKS), min(n, int((t0 + 2.0) * TICKS)))
            d = np.maximum(k / TICKS - t0, 0)
            y[k] = np.maximum(y[k], f0 * np.exp(-d / decay) * (1 - np.exp(-d / 0.045)) * 1.45)
        return y

    def prepare_landscape(self):
        """Build the hills, the forest and the lightning."""
        height = 240
        rows, columns = frame.pixels(height), frame.width
        h = (height - pixel_centers(rows))[:, None].expand(rows, columns)
        x = pixel_centers(columns) - CX
        soft = 0.8 / frame.density
        side = (x.abs() / CX).clamp(0, 1)

        def skyline(s, octaves):
            y = torch.zeros(1, columns, device=DEVICE)
            for f, a in octaves:
                y = y + a * (1 - sample_noise(self.n3, (x / W * f + s)[None], torch.full((1, columns), s * 3.1, device=DEVICE)).abs() * 1.1)
            return y[0]

        self.layers = []
        reach = frame.pixels(4)
        for s, center, border, rise, octave_set in (
            (0.13, 9, 128, 1.9, ((0.31, 0.70), (0.83, 0.26), (2.1, 0.04))),
            (0.47, 4, 82, 2.6, ((0.43, 0.70), (1.10, 0.26), (2.9, 0.04))),
        ):
            crest = (center + border * side**rise) * skyline(s, octave_set).clamp(min=0.05)
            crest = F.avg_pool1d(F.pad(crest[None, None], (reach, reach), mode="replicate"), 2 * reach + 1, 1)[0, 0]
            self.layers.append(smoothstep_t(-soft, soft, crest[None] - h))
        g = torch.Generator().manual_seed(8)
        forest = torch.zeros(rows, columns, device=DEVICE)
        shore = (13 * ((side - 0.60) / 0.40).clamp(0, 1) ** 0.7)[None]
        forest = torch.maximum(forest, smoothstep_t(-soft, soft, shore + 2.0 * sample_noise(self.n3, x[None] / 700, torch.zeros(1, columns, device=DEVICE)) * (shore > 0.5) - h))
        r = torch.rand(260, 5, generator=g)
        for k in range(260):
            border = 1 - r[k, 0].item() ** 1.5 * 0.40
            sign = 1 if r[k, 1].item() > 0.5 else -1
            x0 = sign * border * CX
            size = (22 + 62 * ((border - 0.60) / 0.40) ** 1.25) * (0.55 + 0.55 * r[k, 2].item())
            foot = 11 * max(0.0, (border - 0.60) / 0.40) ** 0.7
            a, b = int(max(0, x0 + CX - 30) * frame.density), int(min(W, x0 + CX + 30) * frame.density)
            if b - a < 4:
                continue
            hh, xx = h[:, a:b], (x[a:b][None] - x0).expand(rows, b - a)
            u = ((foot + size - hh) / size).clamp(0, 1.02)
            tooth = torch.frac(u * (6 + size / 9) + r[k, 3].item())
            half_width = size * (0.17 + 0.06 * r[k, 4].item()) * u**0.9 * (0.50 + 0.62 * tooth)
            half_width = half_width * (1 + 0.22 * sample_noise(self.n3, xx / 60 + r[k, 3].item(), hh / 40))
            tree = smoothstep_t(-0.75 * soft, 0.75 * soft, half_width - xx.abs()) * (hh < foot + size) * (hh > 0)
            forest[:, a:b] = torch.maximum(forest[:, a:b], tree)
        self.layers.append(gaussian_blur(forest[None], 0.5, 0.5)[0])
        self.layers = torch.stack(self.layers)
        self.edges = (self.layers - F.pad(self.layers, (0, 0, max(1, frame.pixels(2)), 0))[:, :rows]).clamp(min=0)
        self.bolts = [(t0, lightning_bolt(40 + k, a, b)) for k, (t0, a, b) in enumerate(self.timeline.lightning)]

    def prepare_foreground(self):
        """Load the reeds and scatter sparks and motes."""
        reeds = []
        self.reed_size = 610, 515
        height, width = self.reed_size
        for side in (0, 1):
            for layer in (0, 1, 2):
                img = read_png(REEDS / f"{('left', 'right')[side]}_{layer}.png").float()[None, None] / 255
                img = F.interpolate(img, (frame.pixels(height), frame.pixels(width)), mode="area")[0]
                reeds.append(gaussian_blur(img, 1.6 + 0.6 * layer, 1.6 + 0.6 * layer))
        self.reeds = torch.stack(reeds)
        self.reed_columns = frame.pixels(width + 280)
        left, right = (pixel_centers(self.reed_columns, first).expand(3, 1, -1) for first in (0, frame.width - self.reed_columns))
        self.reed_x = torch.cat((left, right))
        self.reed_layer = color(0, 1, 2, 0, 1, 2)
        self.reed_side = color(0, 0, 0, 1, 1, 1)
        y = pixel_centers(frame.height)[:, None].expand(frame.height, frame.width)
        x = pixel_centers(frame.width)[None, :].expand(frame.height, frame.width)
        self.px, self.py = x, y
        self.vignette = 1 - 0.40 * ((((x - CX) / (W * 0.66)) ** 2 + ((y - H * 0.50) / (H * 0.84)) ** 2) ** 1.5).clamp(0, 1)
        g = torch.Generator().manual_seed(91)
        self.spark_seeds = torch.rand(6, 420, generator=g).to(DEVICE)
        self.mote_seeds = torch.rand(6, 70, generator=g).to(DEVICE)

    def palette(self, t, n, p):
        """Colours of the sky for the current heat."""
        c, f = p["heat"], p["fury"]
        p["tone"] = mix(three_way(color(0.80, 0.93, 1.06), color(1.04, 0.74, 0.96), color(1.26, 0.52, 0.15), c), color(1.28, 0.27, 0.075), 0.85 * f)
        zenith = mix(three_way(color(0.0019, 0.0046, 0.0105), color(0.0050, 0.0032, 0.0105), color(0.0062, 0.0026, 0.0028), c), color(0.0052, 0.0011, 0.0014), f)
        horizon = mix(three_way(color(0.0125, 0.0270, 0.0370), color(0.0390, 0.0170, 0.0400), color(0.0700, 0.0185, 0.0062), c), color(0.0720, 0.0085, 0.0040), f)
        ambient = mix(three_way(color(0.0080, 0.0150, 0.0230), color(0.0170, 0.0100, 0.0220), color(0.0220, 0.0075, 0.0050), c), color(0.0180, 0.0032, 0.0032), f)
        return zenith, horizon, ambient

    def render_air(self, t, n, camera, p):
        """Draw everything above the horizon."""
        height = camera.height
        x, h = camera.x[:height], camera.h[:height]
        zenith, horizon, ambient = self.palette(t, n, p)
        stars = self.sky.stars(t, camera)
        corona, moon, rho, ang = self.eclipse.corona(t, x, h, p)
        clouds = self.sky.clouds(n, lambda m: keyframes(self.curves["clouds"], m / TICKS), self.drift, self.angles, camera)
        distance = (rho - 1).abs() * DISC_RADIUS / FOCAL
        phase = 0.085 + 0.95 * torch.exp(-distance / 0.085) + 0.30 * torch.exp(-distance / 0.30)
        phase = phase * (1 - 0.70 * moon)
        dimming = 1 - 0.55 * p["heat"]
        far = smoothstep_t(1.35, 3.2, rho)
        sky = zenith * (1 - 0.35 * far) + horizon * torch.exp(-h / 175) + stars * dimming * smoothstep_t(6, 150, h) * mix(0.80, 3.4, far)
        veiled = horizon * (0.08 + 0.55 * torch.exp(-h / 80)) + zenith * 0.30
        sky = sky * (1 - moon) + veiled * moon
        for t0, x0, h0, x1, h1, duration, tail in self.timeline.shooting_stars:
            trail = self.sky.shooting_star((t - t0) / duration, direction(x0, h0, self.timeline.tilt_at(t0)), direction(x1, h1, self.timeline.tilt_at(t0 + duration)), tail, camera)
            if trail is not None:
                sky = sky + trail * smoothstep_t(10, 90, h)
        clear = 1 - 0.985 * smoothstep_t(1.012, 0.915, rho)
        clear = clear * (1 - 0.62 * smoothstep_t(230, 600, h))
        opaque = (1 - clouds[2]) * clear
        through = 1 - opaque * mix(0.22, 0.88, smoothstep_t(1.02, 1.55, rho))
        cloud_light = p["tone"] * p["light"]
        below = torch.exp(-h / 78) * 0.36 * (1 - 0.8 * min(p["heat"] * 2.5, 1.0))
        corona = corona * torch.exp(-below * color(0.30, 0.86, 1.62))
        img = sky * (1 - opaque) + corona * 0.82 * through + (cloud_light * clouds[0] * phase * 0.62 + ambient * clouds[1] * 1.25) * clear
        for t0, drawing in self.bolts:
            u = t - t0
            if 0 <= u < 0.75 and camera.angle == 0:
                e = math.exp(-u / 0.10) + 0.55 * math.exp(-max(u - 0.17, 0) / 0.13) * (u > 0.17)
                img = img + upsample(drawing[None], frame.waterline, frame.width) * color(1.0, 0.90, 1.12) * e * 0.62 * (1 - moon) + color(0.10, 0.075, 0.11) * clouds[1] * clear * e
        cap = self.layers.shape[1] / frame.density
        begin = int((h[:, 0] > cap).sum())
        if begin < height:
            region = img[:, begin:]
            hh, xx = h[begin:], x[begin:]
            focus = torch.exp(-(((xx.abs() - DISC_RADIUS) / 330) ** 2)) * smoothstep_t(DISC_RADIUS * 0.99 - 6, DISC_RADIUS * 1.04 + 8, xx.abs()) * p["light"]
            layers, edges = sample_image(torch.cat((self.layers, self.edges)), xx + CX, cap - hh, "border").split(3)
            for k, (m, edge, haze) in enumerate(zip(layers, edges, (0.62, 0.36, 0.10))):
                tint = zenith * 0.55 + horizon * haze * (0.55 + 0.45 * torch.exp(-hh / 60)) + p["tone"] * edge * focus * (0.20, 0.13, 0.05)[k]
                region = region * (1 - m) + tint * m
            bank = sample_noise(self.n1, xx / 2600 + t * 0.0042, hh / 900 + t * 0.0010) + 0.55 * sample_noise(self.n3, xx / 3100 - t * 0.0030, hh / 760)
            gauze = smoothstep_t(-0.5, 1.9, bank) * torch.exp(-((hh / 34) ** 1.3)) * mix(0.62, 0.34, min(p["swell"], 1.0))
            region = region * (1 - gauze) + (horizon * 1.25 + p["tone"] * 0.035 * focus) * gauze
            img = torch.cat((img[:, :begin], region), 1)
        return img, horizon, moon, x, h

    def sparks(self, t, p):
        """Embers that rise from the disc."""
        canvas = torch.zeros(frame.waterline, frame.width, device=DEVICE)
        c = self.spark_seeds
        if p["fire"] <= 0.12:
            return 0.0
        life = 1.7 + 2.6 * c[0]
        phase = (t / life + c[1]) % 1
        age = phase * life
        a = c[2] * math.pi
        border = c[5] < 0.6
        x0 = torch.where(border, CX + torch.cos(a) * DISC_RADIUS, c[2] * W)
        y0 = torch.where(border, WATERLINE - torch.sin(a) * DISC_RADIUS, torch.full_like(a, WATERLINE + 5.0))
        x = x0 + age * (c[3] - 0.5) * 130 + 26 * torch.sin(age * 2.4 + c[4] * 6.3) + age * (22 + 210 * p["wind"] ** 1.5)
        y = y0 - age * (60 + 130 * c[4])
        weight = torch.sin(phase * math.pi) * (0.4 + 2.2 * c[3] ** 3) * (0.65 + 0.35 * torch.sin(t * 14 + c[1] * 40)) * (c[1] < min(1.0, p["fire"] * 0.75))
        splat(canvas, x, y, weight * min(1.0, p["fire"]) * 7.0)
        soft = gaussian_blur(canvas[None], 0.8, 0.8) + 0.5 * gaussian_blur(canvas[None], 2.4, 2.4)
        return soft * color(2.0, 0.62, 0.13)

    def motes(self, t, p):
        """Specks of light floating near the camera."""
        c = self.mote_seeds
        x = (c[0] * 1.2 - 0.1 + t * (0.004 + 0.010 * c[1]) * (0.5 + p["wind"] * 2)) % 1.2 - 0.1
        y = (c[2] * 1.2 - 0.1 + 0.018 * torch.sin(t * (0.25 + 0.3 * c[3]) + c[4] * 6.3) - t * 0.0035 * c[1] + p["angle"] * FOCAL / H) % 1.2 - 0.1
        sparkle = (0.45 + 0.55 * torch.sin(t * (0.5 + 0.8 * c[5]) + c[3] * 6.3)).clamp(min=0) * (0.25 + c[4] ** 2)
        canvas = torch.zeros(2, frame.height // 2, frame.width // 2, device=DEVICE)
        far = c[1] < 0.6
        splat(canvas, x * W / 2, y * H / 2, torch.stack((sparkle * far, sparkle * ~far)))
        layer = gaussian_blur(canvas[:1], 0.9, 0.9) * 0.55 + gaussian_blur(canvas[1:], 2.6, 2.6) * 2.0
        return upsample(layer, frame.height, frame.width) * (p["tone"] * 0.75)

    def integrate(self, shared, moon, layers, t, n, p):
        """Place the words in the scene, lit by the corona, and prepare their reflection."""
        (tx, ta), (rx, ra) = layers
        fire, tone, light = min(p["fire"], 1.0), p["tone"], p["light"]
        ax, ay = self.px[: frame.waterline] - CX, WATERLINE - self.py[: frame.waterline]
        average = gaussian_blur(downsample(shared.clamp(max=2.5), 8), 5, 5)
        ambient = upsample(average, frame.waterline, frame.width)
        level = ambient.mean(0, keepdim=True)
        tint = (ambient / (level + 0.010)).clamp(0, 2.0)
        shadows = upsample(gaussian_blur(downsample(torch.stack((ta, ra)), 4), 11, 9), frame.waterline, frame.width)
        mirror = shared * (1 - 0.72 * smoothstep_t(0.0, 0.28, shadows[1]))
        mirror = mirror * (1 - ra) + rx * mix(1.0, tint, 0.20) * 0.95
        soft = gaussian_blur(ta[None], 1.3, 1.3)[0]
        gx = F.pad(soft[:, 2:] - soft[:, :-2], (1, 1))
        gy = F.pad(soft[2:] - soft[:-2], (0, 0, 1, 1))
        r = torch.sqrt(ax**2 + ay**2) + 1
        radius = DISC_RADIUS * p["zoom"]
        side = torch.sign(radius - r)
        facing = -(gx * ax - gy * ay) / r * side * 2.6 * frame.density
        near = torch.exp(-(((r - radius) / 230) ** 2))
        grain = 0.94 + 0.06 * torch.tanh(1.5 * sample_noise(self.n3, ax / 610, ay / 330))
        lettering = tx * mix(1.0, tint, 0.16) * (0.86 + 0.16 * fire) * grain * (1 + 0.38 * facing.clamp(-1, 0))
        lettering = lettering + tone * facing.clamp(0, 1) * (0.16 + 0.85 * near) * ta * 0.62 * light
        outside = 1 - moon
        background = shared * (1 - (0.42 + 0.555 * outside) * smoothstep_t(0.0, mix(0.26, 0.15, outside), shadows[0]))
        wind = float(self.drift[n])
        gauze = 0.5 + 0.5 * torch.tanh(1.5 * sample_noise(self.n1, ax / W * 1.1 - wind * 0.000030, ay / WATERLINE * 1.2 + t * 0.008))
        visible = 1 - (0.02 + 0.11 * gauze)
        return background * (1 - ta * visible) + lettering * visible, mirror

    def shake(self, img, t, n, p):
        """Handheld motion, tremor on the beat and heat haze."""
        heat = 1.2 * smoothstep(0.35, 1.0, p["fire"])
        strength = smoothstep(0.55, 1.0, p["fire"]) * (0.20 + 0.80 * float(self.jolt[n])) * (0.9 + 0.25 * p["fury"])
        g = 2 * math.pi * t
        ox = 2.6 * math.sin(t * 0.31) + 1.3 * math.sin(t * 0.73 + 1.1) + strength * (2.7 * math.sin(7.3 * g) + 1.6 * math.sin(11.9 * g + 1.3))
        oy = 1.8 * math.sin(t * 0.27 + 0.6) + 0.9 * math.sin(t * 0.61) + strength * (2.3 * math.sin(8.1 * g + 0.7) + 1.4 * math.sin(13.1 * g))
        tilt = 0.0007 * math.sin(t * 0.19) + strength * 0.0009 * math.sin(5.3 * g)
        z = 0.9945
        dx, dy = (self.px - CX) * z, (self.py - H / 2) * z
        x = CX + dx - dy * tilt + ox
        y = H / 2 + dy + dx * tilt + oy
        if heat > 0.02:
            above = smoothstep_t(WATERLINE + 6, WATERLINE - 40, self.py) * heat
            rise = float(self.flow[n]) * 0.30
            x = x + sample_noise(self.n3, self.px / 1300, self.py / 1000 + rise) * above
            y = y + sample_noise(self.n3, self.px / 1300 + 0.5, self.py / 1000 + rise) * above * 0.6
        grid = torch.stack((x / W * 2 - 1, y / H * 2 - 1), -1)[None]
        return F.grid_sample(img[None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0].clamp(min=0)

    def render_reeds(self, img, t, p, horizon, camera):
        """Draw the reeds of the shore bending in the wind."""
        w, wind_phase = p["wind"], p["wind_phase"]
        a1 = min(p["swell"], 1.0)
        black = color(0.0009, 0.0012, 0.0014) + horizon * 0.035
        gust = 0.78 + 0.22 * math.sin(wind_phase * 0.27) + 0.16 * math.sin(wind_phase * 0.61 + 2.0)
        height, width = self.reed_size
        side, layer = self.reed_side, self.reed_layer
        rows = slice(frame.pixels(H - height + 20), frame.height)
        x = CX + (self.reed_x - CX) * camera.stretch[rows]
        y = WATERLINE - camera.h[None, rows, :1]
        rise = ((H + 30 - y) / height).clamp(0, 1) ** 1.8
        f = 1.7 * layer + 0.9 * side
        breeze = torch.sin(wind_phase - x / 170 + f) + 0.42 * torch.sin(wind_phase * 1.9 - x / 95 + 2.1 * f) + (0.14 + 0.30 * w) * torch.sin(wind_phase * 4.6 - x / 58 + 3.3 * f)
        lean = (6 + 150 * w**1.6) * (gust + 0.10 * p["hit"]) * (1 + 0.10 * layer)
        sway = (13 + 34 * w + 4 * layer) * gust * breeze + lean
        xo = x - sway * rise + 40 * w + 34 + side * (width - W - 60)
        yo = y - (H - height) - 40 - 0.17 * sway.abs() * rise
        leaves = F.grid_sample(self.reeds, torch.stack((xo / width * 2 - 1, yo / height * 2 - 1), -1), mode="bilinear", padding_mode="zeros", align_corners=False)
        for k, a in enumerate(leaves):
            tint = black + p["tone"] * ((0.0025 + 0.0020 * (k % 3)) * p["light"]) * rise
            region = img[:, rows, : self.reed_columns] if k < 3 else img[:, rows, -self.reed_columns :]
            region.mul_(1 - a).add_(tint * a)
        if w > 0.25:
            strip = slice(frame.pixels(WATERLINE + 6 - 250), frame.pixels(WATERLINE + 6 + 250))
            px, py = self.px[strip], self.py[strip]
            u, vy = px / 5200 - wind_phase * 0.060, py / 760
            wisp = sample_noise(self.n3, u, vy) + 0.5 * sample_noise(self.n3, u * 2.4 - wind_phase * 0.05, vy * 1.9 + 0.3)
            wisp = smoothstep_t(0.5, 2.4, wisp) * torch.exp(-(((py - WATERLINE - 6) / 62) ** 2)) * (smoothstep(0.25, 1.0, w) * 0.30)
            img[:, strip].mul_(1 - wisp).add_((p["tone"] * 0.10 * p["light"] + horizon * 0.9) * wisp)
        return img

    def develop(self, img, t, p):
        """Glow, vignette, tone mapping, grain and conversion to 8 bits."""
        small = downsample(img, 4)
        bright = (small - 0.75).clamp(min=0)
        bright = bright / (1 + 0.10 * bright)
        tiny = downsample(bright, 4)
        halo = gaussian_blur(bright, 3.5, 3.5) * 0.15 + gaussian_blur(bright, 12, 12) * 0.095
        wide = gaussian_blur(tiny, 11, 11) * color(1.12, 0.96, 0.86) * 0.085
        streak = gaussian_blur((tiny - 1.6).clamp(min=0), 34, 0.7) * color(0.45, 0.72, 1.15) * 0.055
        img = img + upsample(halo, frame.height, frame.width) + upsample(wide + streak, frame.height, frame.width)
        img = img * self.vignette * keyframes(self.curves["fade"], t) * 1.02
        gray = (img * color(0.2126, 0.7152, 0.0722)).sum(0, keepdim=True)
        img = (gray + (img - gray) * 1.07).clamp(min=0)
        img = (img * (2.51 * img + 0.03)) / (img * (2.43 * img + 0.59) + 0.14)
        img = torch.where(img <= 0.0031308, img * 12.92, 1.055 * img.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
        grain = torch.randn(1, frame.height, frame.width, device=DEVICE) * (0.0042 * (1 - 0.6 * img.mean(0, keepdim=True)))
        img = img + grain + (torch.rand(3, frame.height, frame.width, device=DEVICE) - 0.5) / 255
        return (img.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous()

    def frame(self, t):
        """Render the frame at ``t`` seconds as an 8-bit RGB tensor."""
        n = min(int(round(t * TICKS)), int(self.timeline.duration * TICKS))
        m = min(n, len(self.features["bass"]) - 1)
        hit = min(float(self.kick[n]) * 0.50 + float(self.snare[n]) * 0.10, 0.8)
        heat = keyframes(self.curves["heat"], t)
        camera = Camera(float(self.angles[n])) if self.angles[n] else self.still_camera
        p = dict(
            swell=keyframes(self.curves["swell"], t), fire=keyframes(self.curves["fire"], t), silt=keyframes(self.curves["silt"], t), heat=heat, fury=smoothstep(0.89, 1.0, heat), hit=hit,
            wind=keyframes(self.curves["wind"], t) / 3.7, wind_phase=float(self.wind_phases[n]), zoom=keyframes(self.curves["zoom"], t), flow=float(self.flow[n]), angle=camera.angle,
        )
        p["light"] = keyframes(self.curves["light"], t) * (0.90 + 0.08 * float(self.features["vocals"][m]) + 0.12 * hit)
        for t0 in self.timeline.light_pulses:
            p["light"] *= 1 + 0.30 * smoothstep(t0 - 0.2, t0 + 0.6, t) * (1 - smoothstep(t0 + 0.8, t0 + 3.0, t))
        img, horizon, moon, x, h = self.render_air(t, n, camera, p)
        ta = None
        if camera is self.still_camera:
            layers = self.lyrics.draw(t, heat)
            mirror = img
            if bool(layers[0][1].max() > 0.003) or bool(layers[1][1].max() > 0.003):
                ta = layers[0][1]
                img, mirror = self.integrate(img, moon, layers, t, n, p)
            sparks = self.sparks(t, p)
            img, mirror = img + sparks, mirror + sparks
        else:
            mirror = img
        if camera.height < frame.height:
            drops = []
            for k, t0 in enumerate(self.timeline.drops):
                d = t - t0
                if 0 < d < 7:
                    drops.append((math.sin(k * 2.4) * 2.6, 9.5 + 3.5 * math.cos(k * 1.7), d, 1.0))
            for q in self.lyrics.find("drop") + self.lyrics.find("fall"):
                d = t - q["start"] - (0.14 if q["effect"] == "drop" else 0.45)
                if 0 < d < 5:
                    drops.append(((q["cx"] - CX) / FOCAL * 12, 12.0, d, 1.5))
            img = torch.cat((img, self.water.paint(t, camera, mirror, p, horizon, drops)), 1)
        if camera.angle < 0.6:
            img = self.render_reeds(img.contiguous(), t, p, horizon, camera)
        img = img + self.motes(t, p)
        for start, stop in self.timeline.light_beams:
            beam = smoothstep(start, start + 0.7, t) * (1 - smoothstep(stop - 0.8, stop, t))
            if beam:
                ax, ay = self.px[: frame.waterline] - CX, WATERLINE - self.py[: frame.waterline]
                height = smoothstep_t(0, 40, 720 * smoothstep(start, start + 1.3, t) - ay)
                img[:, : frame.waterline] += p["tone"] * (torch.exp(-((ax / 1.5) ** 2)) * 1.2 + 0.05 / (1 + (ax / 14) ** 2)) * beam * height
        for start, stop in self.blackouts:
            blindness = smoothstep(-0.25, 0.30, t - start) * (1 - smoothstep(stop, stop + 2.5, t))
            if ta is not None and blindness:
                img = img * (1 - 0.90 * blindness * (1 - F.pad(ta, (0, 0, 0, frame.height - frame.waterline))))
        img = self.shake(img, t, n, p)
        return self.develop(img, t, p)
