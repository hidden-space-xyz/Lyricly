"""The complete picture: composes the sky, the eclipse, the words, the water and the shore."""

import math
from importlib.resources import files

import numpy as np
import torch
import torch.nn.functional as F

from ...easing import mix, smoothstep
from ...geometry import CX, FOCAL, frame, H, TICKS
from ...render import scene
from ...render.core import Camera, color, DEVICE, direction, downsample, gaussian_blur, pixel_centers, read_png, smoothstep_t, upsample
from ...render.sky import Sky
from .composition import WATERLINE
from .eclipse import Eclipse
from .kernels import load
from .shore import build_shore, lightning_bolt
from .water import Water

REEDS = files(__package__) / "assets" / "reeds"


def three_way(a, b, c, u):
    """Blend three values along ``u``, with the middle one around 0.4."""
    return mix(a, b, smoothstep(0.0, 0.40, u)) if u < 0.40 else mix(b, c, smoothstep(0.40, 0.78, u))


class Scene(scene.Scene):
    """The lake at night, with the camera on the shore."""

    HORIZON = WATERLINE

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.rows = frame.rows_above(WATERLINE)
        self.sky = Sky(self.n1, self.n3, WATERLINE)
        self.eclipse = Eclipse(self.n1, self.n2, self.n3)
        self.water = Water(self.n1, self.n3)
        times = [k / TICKS for k in range(self.ticks)]
        v = np.array([self.level("wind", t) for t in times])
        self.drift = 166500 + np.cumsum(18 + 60 * v**1.5) / TICKS
        self.wind_phases = np.cumsum(0.82 * (1 + 1.5 * v / 3.7)) / TICKS
        self.angles = np.array([timeline.tilt_at(t) for t in times])
        self.still_camera = Camera(0.0, WATERLINE)
        self.flow = np.cumsum([0.55 + 1.05 * self.level("fire", t) for t in times]) / TICKS
        self.layers = build_shore(self.n3)
        self.bolts = [(t0, lightning_bolt(40 + k, a, b)) for k, (t0, a, b) in enumerate(timeline.lightning)]
        self.prepare_foreground()
        height, width = self.reed_size
        self.air, self.integrate_kernel, self.reeds_kernel = load(
            "scene", "air", "integrate", "reeds", REED_HEIGHT=height, REED_WIDTH=width, MIST_END=frame.pixels(WATERLINE + 6 + 250)
        )
        self.scatter_sparks, self.scatter_motes = load("particles", "sparks", "motes")

    def reset(self):
        self.sky.cloud_keys = {}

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
        clouds = self.sky.clouds(n, lambda m: self.level("clouds", m / TICKS), self.drift, self.angles, camera)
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
                light = upsample(drawing[None], self.rows, frame.width) * e
                bolt, flash = bolt + light if flash else light, flash + e
        img = torch.empty(3, height, frame.width, device=DEVICE)
        self.air(
            height, frame.width, img, stars, corona, moon, rho, clouds, x, h[:, 0].contiguous(), palette, self.layers, self.layers.shape[1],
            sum(trails) if trails else palette, len(trails), bolt, flash, self.n1, self.n3, height, frame.width, float(t), float(p["heat"]), float(p["light"]), float(p["swell"]),
        )
        return img, horizon, moon

    def sparks(self, t, p):
        """Embers that rise from the disc."""
        canvas = torch.zeros(1, self.rows, frame.width, device=DEVICE)
        self.scatter_sparks.scatter(420, canvas, self.spark_seeds, 420, self.rows, frame.width, float(t), float(p["fire"]), float(p["wind"]))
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

    def draw(self, t):
        n = self.tick(t)
        hit = min(float(self.rhythm.kick[n]) * 0.50 + float(self.rhythm.snare[n]) * 0.10, 0.8)
        heat = self.level("heat", t)
        camera = Camera(float(self.angles[n]), WATERLINE) if self.angles[n] else self.still_camera
        p = dict(
            swell=self.level("swell", t), fire=self.level("fire", t), silt=self.level("silt", t), heat=heat, fury=smoothstep(0.89, 1.0, heat), hit=hit,
            wind=self.level("wind", t) / 3.7, wind_phase=float(self.wind_phases[n]), zoom=self.level("zoom", t), flow=float(self.flow[n]), angle=camera.angle,
        )
        p["light"] = self.level("light", t) * (0.90 + 0.08 * float(self.rhythm.vocals[n]) + 0.12 * hit)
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
                ax, ay = self.px[: self.rows] - CX, WATERLINE - self.py[: self.rows]
                height = smoothstep_t(0, 40, 720 * smoothstep(start, start + 1.3, t) - ay)
                img[:, : self.rows] += p["tone"] * (torch.exp(-((ax / 1.5) ** 2)) * 1.2 + 0.05 / (1 + (ax / 14) ** 2)) * beam * height
        img = self.black_out(img, t, ta)
        tremor = smoothstep(0.55, 1.0, p["fire"]) * (0.20 + 0.80 * float(self.rhythm.jolt[n])) * (0.9 + 0.25 * p["fury"])
        return self.lens.shake(img, t, tremor, 1.2 * smoothstep(0.35, 1.0, p["fire"]), p["flow"] * 0.30)
