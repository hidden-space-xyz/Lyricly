"""The complete picture: composes the sky, the dunes, the ship, the words and the sandstorm as the camera sees them."""

import numpy as np
import torch

from ...geometry import frame, TICKS
from ...render.core import DEVICE, downsample, gaussian_blur
from ...render.night import blend_colors, NightScene
from ...render.rig import Rig, wander
from .composition import HORIZON, Moon, title_width, WORDS_END
from .debris import Debris
from .dunes import Dunes
from .kernels import load
from .moon import draw_moon
from .palette import COLORS, stage
from .ship import Ship, SPOUTS, STEP
from .storm import Storm
from .texture import GRAINS, RIPPLES

SHARPEST = 26.0
MOUND = 0.32
PACE = 9.0
BREEZE = 0.56
CLEAR_OF_HULL = 0.7


class Scene(NightScene):
    """The desert at night, with the camera on the sand in front of the ship."""

    HORIZON = HORIZON
    WORDS_END = WORDS_END
    TITLE_WIDTH = staticmethod(title_width)
    MOON = Moon()

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        loft, raise_ground, self.probe, lighten, skim = load("ground", "loft", "raise", "probe", "lighten", "skim", **self.MOON.constants)
        self.backdrop, self.blend, self.veil = load("scene", "backdrop", "blend", "veil", include=("view", "lettering", "relief", "ship", "dunes", "loose"), RIPPLES=RIPPLES, GRAINS=GRAINS, CLEAR_OF_HULL=CLEAR_OF_HULL, fast=True, **self.MOON.constants)
        t = np.arange(self.ticks) / TICKS
        wind, storm, push = (np.array([self.level(curve, s) for s in t]) for curve in ("wind", "storm", "push"))
        gust = (0.5 + 0.5 * wander(t, 20, 0.10, 0.42)).clip(0, 1.1)
        self.speed = wind * (0.78 + 0.52 * gust) * (1 + 0.20 * np.minimum(self.rhythm.kick[: self.ticks], 1.2))
        self.storm = storm * (0.80 + 0.36 * gust)
        self.drift = np.cumsum(self.speed) / TICKS
        self.cloud_drift = 212000 + np.cumsum(16 + 8 * wind) / TICKS
        self.sway = np.minimum(self.speed / 22, 1.2) * (0.55 + 0.45 * wander(t, 21, 0.25, 0.9))
        self.beat = np.cumsum(2.0 + 0.40 * self.speed) / TICKS
        self.shiver = 0.10 * np.minimum(self.speed / 22, 1.3) ** 2 * wander(t, 22, 0.8, 3.0) + 0.16 * np.minimum(self.storm, 1.2) ** 3 * self.rhythm.jolt[: self.ticks]
        self.rig = Rig(storm, gust, push, self.rhythm)
        self.flow = np.clip(np.maximum(1.15 * self.storm, BREEZE * (0.75 + 0.75 * gust)), 0, 1)
        self.pace = np.maximum(self.speed, 1.5 + PACE * self.flow)
        self.run = np.cumsum(self.pace) / TICKS
        self.dunes = Dunes(raise_ground, lighten, skim, wind, self.run, TICKS)
        self.ship = Ship(loft, self.bury, timeline, lambda s: self.level("damage", s), self.rhythm, self.speed)
        self.debris = Debris(self.ship, self.speed, lambda n: self.dunes.numbers(n, self.mounds(n / TICKS)), self.ticks)
        self.dust = Storm(self.n1, len(SPOUTS), self.MOON)
        self.moon_disc = draw_moon(self.MOON)
        self.samples = 4 if frame.density < 2 else 2

    def ground_state(self, t):
        """Numbers that shape the ground at an instant, without the small mounds under the ship."""
        return self.dunes.state(self.tick(t))

    def mounds(self, t):
        """Where the sand that pours from the ship piles up, and how high."""
        return [(*spot, MOUND * (0.6 + 0.4 * temper)) for spot, temper in zip(self.ship.spouts(t).tolist(), self.ship.tempers.tolist())]

    def bury(self, points):
        """Height of the sand over some points at every ``STEP`` seconds, without what the ship itself gathers."""
        spots = torch.from_numpy(points.astype(np.float32)).contiguous().to(DEVICE)
        rows = []
        for t in np.arange(0, self.timeline.duration, STEP):
            heights = torch.empty(len(spots), device=DEVICE)
            self.probe.scatter(len(spots), heights, spots, spots, spots, self.ground_state(t), len(spots))
            rows.append(heights)
        return torch.stack(rows).cpu().numpy()

    def draw(self, t):
        n = self.tick(t)
        camera, storm, drift, speed = self.camera(n), float(self.storm[n]), float(self.drift[n]), float(min(self.speed[n], SHARPEST))
        hit = min(float(self.rhythm.kick[n]) * 0.40 + float(self.rhythm.snare[n]) * 0.10, 0.7)
        light = float(self.level("light", t) * (0.94 + 0.06 * float(self.rhythm.vocals[n]) + 0.07 * hit))
        flow, run, pace = float(self.flow[n]), float(self.run[n]), float(min(self.pace[n], SHARPEST))
        size = frame.height, frame.width
        colors = torch.from_numpy(blend_colors(COLORS, stage(self.level("storm", t)))).to(DEVICE)
        rig = self.rig.at(n, camera.angle)
        state, planks = self.dunes.state(n, self.mounds(t)), torch.from_numpy(self.ship.state(t)).to(DEVICE)
        pose = torch.from_numpy(self.ship.pose(t, float(self.sway[n]), float(self.beat[n]), float(self.speed[n]) / 22, float(self.shiver[n]), self.debris.bowsprit(n))).to(DEVICE)
        loose, count = self.debris.loose(n, t)
        ground, lights, crests = self.dunes.survey(self.ship.hull, pose, state)
        stars = self.sky.stars(t, camera)
        clouds = self.sky.clouds(n, lambda m: self.level("clouds", m / TICKS), self.cloud_drift, self.angles, camera)
        trails = self.trails(t, camera, colors[0][:, None, None])
        shared = torch.empty(4, *size, device=DEVICE)
        self.backdrop(
            *size, shared, stars.contiguous(), clouds.contiguous(), camera.height, sum(trails).contiguous() if trails else colors, len(trails), ground, crests, lights, *lights.shape[1:], self.dunes.ripples, self.dunes.speckle,
            self.ship.hull, planks, pose, loose, count, rig, colors, self.n1, self.n3, self.moon_disc, len(self.moon_disc), *size, self.samples, float(t), light, storm, drift, flow, run,
        )
        img, depth = shared[:3], shared[3].contiguous()
        dust = self.dust.dust(depth, rig, drift, storm)
        behind, front, near = self.dust.grains(t, camera.angle, rig, depth, ground, run, pace, flow, speed, storm, self.ship.pouring(t, self.level("trickle", t)), *self.debris.breaks(t), *self.debris.splashes(t))
        layers = self.lyrics.draw(t, 0.0)
        average = shadows = soft = cast = colors
        average_size, shadow_size, word_rows = (1, 1), (1, 1), 0
        if layers is not None:
            word_rows = layers.shape[2]
            average = gaussian_blur(downsample(img.clamp(max=2.5), 8), 5, 5)
            shadows = gaussian_blur(downsample(layers[:1, 3], 4), 12, 10)
            soft = gaussian_blur(layers[:1, 3], 1.3, 1.3)
            cast = gaussian_blur(downsample(layers[1, :3] * layers[1, 3:], 4), 16, 9)
            average_size, shadow_size = average.shape[1:], shadows.shape[1:]
        output = torch.empty(4, *size, device=DEVICE)
        self.blend(
            *size, output, shared, dust, *dust.shape[1:], behind, layers if word_rows else colors, word_rows, average, *average_size, shadows, *shadow_size, soft, cast, rig, colors, self.n3, *size, light, storm,
        )
        self.veil(*size, output, dust, *dust.shape[1:], front, near, rig, colors, *size, light)
        return self.black_out(output[:3], t, output[3] if word_rows else None)
