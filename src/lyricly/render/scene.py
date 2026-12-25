"""The complete picture: composes the sky, the eclipse, the words, the water and the lens."""

import math
from importlib.resources import files

import numpy as np
import torch
import torch.nn.functional as F

from .water import Water
from ..geometry import CX, FOCAL, frame, H, TICKS, W, WATERLINE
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
    sample_noise,
    smoothstep,
    smoothstep_t,
    three_way,
    upsample,
)
from .kernels import load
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
        height, width = self.reed_size
        self.air, self.integrate_kernel, self.reeds_kernel = load(
            "scene", "air", "integrate", "reeds", REED_HEIGHT=height, REED_WIDTH=width, MIST_END=frame.pixels(WATERLINE + 6 + 250)
        )
        self.scatter_sparks, self.scatter_motes = load("particles", "sparks", "motes")
        self.shake_kernel, self.develop_kernel = load("lens", "shake", "develop")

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
        layers = torch.stack(self.layers)
        self.layers = torch.cat((layers, (layers - F.pad(layers, (0, 0, max(1, frame.pixels(2)), 0))[:, :rows]).clamp(min=0)))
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
        y = pixel_centers(frame.height)[:, None].expand(frame.height, frame.width)
        x = pixel_centers(frame.width)[None, :].expand(frame.height, frame.width)
        self.px, self.py = x, y
        g = torch.Generator().manual_seed(91)
        self.spark_seeds = torch.rand(6, 420, generator=g).to(DEVICE)
        self.mote_seeds = torch.rand(6, 70, generator=g).to(DEVICE)

    def palette(self, p):
        """Colours of the light, the zenith, the horizon and the shaded clouds for the current heat."""
        c, f = p["heat"], p["fury"]

        def blend(cold, mauve, hot, furious, fury):
            return mix(three_way(*map(np.array, (cold, mauve, hot)), c), np.array(furious), fury)

        colors = np.stack((
            blend((0.80, 0.93, 1.06), (1.04, 0.74, 0.96), (1.26, 0.52, 0.15), (1.28, 0.27, 0.075), 0.85 * f),
            blend((0.0019, 0.0046, 0.0105), (0.0050, 0.0032, 0.0105), (0.0062, 0.0026, 0.0028), (0.0052, 0.0011, 0.0014), f),
            blend((0.0125, 0.0270, 0.0370), (0.0390, 0.0170, 0.0400), (0.0700, 0.0185, 0.0062), (0.0720, 0.0085, 0.0040), f),
            blend((0.0080, 0.0150, 0.0230), (0.0170, 0.0100, 0.0220), (0.0220, 0.0075, 0.0050), (0.0180, 0.0032, 0.0032), f),
        ))
        return torch.from_numpy(colors.astype(np.float32)).to(DEVICE)[..., None, None]

    def render_air(self, t, n, camera, p):
        """Draw everything above the horizon."""
        height = camera.height
        x, h = camera.x[:height], camera.h[:height]
        palette = self.palette(p)
        p["tone"], horizon = palette[0], palette[2]
        stars = self.sky.stars(t, camera)
        corona, moon, rho = self.eclipse.corona(t, x, h, p)
        clouds = self.sky.clouds(n, lambda m: keyframes(self.curves["clouds"], m / TICKS), self.drift, self.angles, camera)
        trails = [
            self.sky.shooting_star((t - t0) / duration, direction(x0, h0, self.timeline.tilt_at(t0)), direction(x1, h1, self.timeline.tilt_at(t0 + duration)), tail, camera)
            for t0, x0, h0, x1, h1, duration, tail in self.timeline.shooting_stars
        ]
        trails = [trail for trail in trails if trail is not None]
        bolt, flash = palette, 0.0
        for t0, drawing in self.bolts:
            u = t - t0
            if 0 <= u < 0.75 and camera.angle == 0:
                e = math.exp(-u / 0.10) + 0.55 * math.exp(-max(u - 0.17, 0) / 0.13) * (u > 0.17)
                light = upsample(drawing[None], frame.waterline, frame.width) * e
                bolt, flash = bolt + light if flash else light, flash + e
        img = torch.empty(3, height, frame.width, device=DEVICE)
        self.air(
            height, frame.width, img, stars, corona, moon, rho, clouds, x, h[:, 0].contiguous(), palette, self.layers, self.layers.shape[1],
            sum(trails) if trails else palette, len(trails), bolt, flash, self.n1, self.n3, height, frame.width, float(t), float(p["heat"]), float(p["light"]), float(p["swell"]),
        )
        return img, horizon, moon

    def sparks(self, t, p):
        """Embers that rise from the disc."""
        canvas = torch.zeros(1, frame.waterline, frame.width, device=DEVICE)
        self.scatter_sparks.scatter(420, canvas, self.spark_seeds, 420, frame.waterline, frame.width, float(t), float(p["fire"]), float(p["wind"]))
        soft = gaussian_blur(canvas, 0.8, 0.8) + 0.5 * gaussian_blur(canvas, 2.4, 2.4)
        return soft * color(2.0, 0.62, 0.13)

    def motes(self, t, p):
        """Specks of light floating near the camera."""
        size = frame.height // 2, frame.width // 2
        canvas = torch.zeros(2, *size, device=DEVICE)
        self.scatter_motes.scatter(70, canvas, self.mote_seeds, 70, *size, float(t), float(p["wind"]), float(p["angle"]))
        layer = gaussian_blur(canvas[:1], 0.9, 0.9) * 0.55 + gaussian_blur(canvas[1:], 2.6, 2.6) * 2.0
        return upsample(layer, frame.height, frame.width) * (p["tone"] * 0.75)

    def integrate(self, shared, moon, layers, t, n, p):
        """Place the words in the scene, lit by the corona, and prepare their reflection."""
        average = gaussian_blur(downsample(shared.clamp(max=2.5), 8), 5, 5)
        shadows = gaussian_blur(downsample(layers[:, 3], 4), 11, 9)
        soft = gaussian_blur(layers[:1, 3], 1.3, 1.3)
        output, mirror = torch.empty_like(shared), torch.empty_like(shared)
        self.integrate_kernel(
            *shared.shape[1:], output, mirror, shared, moon, layers, average, *average.shape[1:], shadows, *shadows.shape[1:], soft, self.n1, self.n3, p["tone"],
            *shared.shape[1:], float(t), float(p["fire"]), float(p["light"]), float(p["zoom"]), float(self.drift[n]),
        )
        return output, mirror

    def shake(self, img, t, n, p):
        """Handheld motion, tremor on the beat and heat haze."""
        heat = 1.2 * smoothstep(0.35, 1.0, p["fire"])
        strength = smoothstep(0.55, 1.0, p["fire"]) * (0.20 + 0.80 * float(self.jolt[n])) * (0.9 + 0.25 * p["fury"])
        g = 2 * math.pi * t
        ox = 2.6 * math.sin(t * 0.31) + 1.3 * math.sin(t * 0.73 + 1.1) + strength * (2.7 * math.sin(7.3 * g) + 1.6 * math.sin(11.9 * g + 1.3))
        oy = 1.8 * math.sin(t * 0.27 + 0.6) + 0.9 * math.sin(t * 0.61) + strength * (2.3 * math.sin(8.1 * g + 0.7) + 1.4 * math.sin(13.1 * g))
        tilt = 0.0007 * math.sin(t * 0.19) + strength * 0.0009 * math.sin(5.3 * g)
        output = torch.empty_like(img)
        self.shake_kernel(frame.height, frame.width, output, img, self.n3, frame.height, frame.width, ox, oy, tilt, float(heat), float(self.flow[n]) * 0.30)
        return output

    def render_reeds(self, img, t, p, horizon, camera):
        """Draw the reeds of the shore bending in the wind."""
        wind_phase = p["wind_phase"]
        gust = 0.78 + 0.22 * math.sin(wind_phase * 0.27) + 0.16 * math.sin(wind_phase * 0.61 + 2.0)
        first, first_reed = frame.pixels(WATERLINE + 6 - 250), frame.pixels(H - self.reed_size[0] + 20)
        rows = frame.height - first
        self.reeds_kernel(
            rows, frame.width, img, self.reeds, *self.reeds.shape[2:], self.reed_columns, camera.stretch[:, 0].contiguous(), camera.h[:, 0].contiguous(), p["tone"], horizon, self.n3,
            first, first_reed, frame.height, rows, frame.width, float(p["wind"]), wind_phase, float(p["hit"]), gust, float(p["light"]),
        )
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
        wide = wide + streak
        size = frame.height, frame.width
        grain, dither = torch.randn(1, *size, device=DEVICE), torch.rand(3, *size, device=DEVICE)
        output = torch.empty(*size, 3, dtype=torch.uint8, device=DEVICE)
        self.develop_kernel(*size, output, img, halo, *halo.shape[1:], wide, *wide.shape[1:], grain, dither, *size, keyframes(self.curves["fade"], t) * 1.02)
        return output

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
        img, horizon, moon = self.render_air(t, n, camera, p)
        ta = None
        if camera is self.still_camera:
            layers = self.lyrics.draw(t, heat)
            mirror = img
            if layers is not None:
                ta = layers[0, 3]
                img, mirror = self.integrate(img, moon, layers, t, n, p)
            if p["fire"] > 0.12:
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
