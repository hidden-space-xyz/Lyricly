"""The complete picture: composes the sky, the mountains, the words and the blizzard."""

import math

import numpy as np
import torch

from ...easing import smoothstep
from ...geometry import frame, TICKS
from ...render.core import DEVICE, downsample, gaussian_blur
from ...render.night import blend_colors, NightScene
from .blizzard import Blizzard, PLUME_STEP, PLUME_TOP
from .composition import FLOOR, HORIZON, title_width
from .kernels import load
from .palette import COLORS
from .terrain import Terrain
from .trees import Trees

FALL = 0.9


class Scene(NightScene):
    """The mountains at night, with the camera on the snow in front of them."""

    HORIZON = HORIZON
    TITLE_WIDTH = staticmethod(title_width)

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.terrain = Terrain(self.n1, self.n3)
        self.blizzard = Blizzard(self.n1, self.n3, self.terrain)
        self.trees = Trees()
        t = np.arange(self.ticks) / TICKS
        wind = np.array([self.level("wind", s) for s in t])
        gust = 1 + 0.16 * np.sin(t * 0.83) + 0.12 * np.sin(t * 1.71 + 1.3) + 0.08 * np.sin(t * 3.9 + 0.4)
        self.speed = wind * gust * (1 + 0.22 * np.minimum(self.rhythm.kick[: self.ticks], 1.2))
        self.drift = np.cumsum(self.speed) / TICKS
        self.cloud_drift = 166500 + np.cumsum(18 + 9 * wind) / TICKS
        self.sway = np.cumsum(0.7 + 0.13 * self.speed) / TICKS
        self.backdrop, self.blend, self.firs, self.veil = load("scene", "backdrop", "blend", "firs", "veil", PLUME_STEP=PLUME_STEP, PLUME_TOP=PLUME_TOP)

    def draw(self, t):
        n = self.tick(t)
        camera, storm, heat = self.camera(n), self.level("storm", t), self.level("heat", t)
        hit = min(float(self.rhythm.kick[n]) * 0.50 + float(self.rhythm.snare[n]) * 0.10, 0.8)
        light = self.level("light", t) * (0.90 + 0.08 * float(self.rhythm.vocals[n]) + 0.14 * hit)
        storm *= 1 + 0.05 * math.sin(t * 0.83)
        drift = float(self.drift[n])
        size = frame.height, frame.width
        colors = torch.from_numpy(blend_colors(COLORS, heat)).to(DEVICE)
        stretch, h = camera.stretch[:, 0].contiguous(), camera.h[:, 0].contiguous()
        stars = self.sky.stars(t, camera)
        clouds = self.sky.clouds(n, lambda m: self.level("clouds", m / TICKS), self.cloud_drift, self.angles, camera)
        trails = self.trails(t, camera, colors[0][:, None, None])
        plume = self.blizzard.plume(t, drift, storm)
        gusts = self.blizzard.gusts(camera, drift, storm)
        behind, front, soft_flakes, large = self.blizzard.flakes(t, camera, drift, FALL * t, self.speed[n], storm)
        ground = self.terrain.layers
        img = torch.empty(3, *size, device=DEVICE)
        self.backdrop(
            *size, img, stars, clouds, camera.height, sum(trails) if trails else colors, len(trails), ground, *ground.shape[1:], self.terrain.left, self.terrain.top,
            plume, *plume.shape[1:], stretch, h, colors, self.n1, self.n3, *size, float(t), float(light), float(storm), drift,
        )
        layers = self.lyrics.draw(t, heat)
        output, ink = torch.empty_like(img), None
        average = shadows = soft = cast = colors
        average_size, shadow_size, word_rows = (1, 1), (1, 1), 0
        if layers is not None:
            ink, word_rows = layers[0, 3], layers.shape[2]
            average = gaussian_blur(downsample(img.clamp(max=2.5), 8), 5, 5)
            shadows = gaussian_blur(downsample(layers[:1, 3], 4), 12, 10)
            soft = gaussian_blur(layers[:1, 3], 1.3, 1.3)
            cast = gaussian_blur(downsample(layers[1, :3] * layers[1, 3:], 4), 16, 9)
            average_size, shadow_size = average.shape[1:], shadows.shape[1:]
        self.blend(
            *size, output, img, gusts, *gusts.shape[1:], behind, layers if word_rows else colors, word_rows, average, *average_size, shadows, *shadow_size, soft, cast,
            stretch, h, colors, self.n3, *size, float(light), float(storm),
        )
        self.firs(
            *size, output, self.trees.table, len(self.trees.table), self.trees.images, stretch, h, colors, self.n1, *size,
            float(light), float(storm), min(self.speed[n] / 42, 1.15), float(self.sway[n]),
        )
        self.veil(*size, output, gusts, *gusts.shape[1:], front, soft_flakes, large, *large.shape[1:], stretch, h, colors, *size, float(light))
        output = self.black_out(output, t, ink)
        fury = smoothstep(0.62, 1.0, storm)
        tremor = fury * (0.22 + 0.78 * float(self.rhythm.jolt[n]))
        return self.lens.shake(output, t, tremor, 0.0, 0.0)
