"""The complete picture: composes the sky, the mountains, the words and the blizzard as the camera sees them."""

import math

import numpy as np
import torch

from ...geometry import CX, frame, TICKS
from ...render.core import DEVICE, downsample, gaussian_blur
from ...render.night import blend_colors, NightScene
from ...render.rig import Rig, wander
from ...render.sky import lightning_bolt
from .blizzard import Blizzard, PLUME_STEP, PLUME_TOP
from .composition import HORIZON, title_width, WORDS_END
from .kernels import load
from .palette import COLORS, stage
from .terrain import FIELD_TOP, Terrain, TOP
from .trees import Trees

FALL = 0.9
FLASH_TIME = 1.4
SHARPEST = 33.0


class Scene(NightScene):
    """The mountains at night, with the camera on the snow in front of them."""

    HORIZON = HORIZON
    WORDS_END = WORDS_END
    TITLE_WIDTH = staticmethod(title_width)

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.terrain = Terrain(self.n1, self.n3)
        self.blizzard = Blizzard(self.n1, self.n3, self.terrain)
        self.trees = Trees()
        t = np.arange(self.ticks) / TICKS
        wind, storm, push = (np.array([self.level(curve, s) for s in t]) for curve in ("wind", "storm", "push"))
        gust = (0.5 + 0.5 * wander(t, 20, 0.10, 0.42)).clip(0, 1.1)
        self.speed = wind * (0.78 + 0.52 * gust) * (1 + 0.20 * np.minimum(self.rhythm.kick[: self.ticks], 1.2))
        self.storm = storm * (0.93 + 0.16 * gust)
        self.drift = np.cumsum(self.speed) / TICKS
        self.cloud_drift = 166500 + np.cumsum(18 + 9 * wind) / TICKS
        self.sway = np.cumsum(0.7 + 0.13 * self.speed) / TICKS
        self.strikes = [self.strike(k, *row, snap="lightning" not in project.events) for k, row in enumerate(timeline.lightning)]
        self.rig = Rig(storm, gust, push, self.rhythm, [strike[0] for strike in self.strikes])
        self.backdrop, self.blend, self.firs, self.veil = load("scene", "backdrop", "blend", "firs", "veil", include=("view", "lettering"), PLUME_STEP=PLUME_STEP, PLUME_TOP=PLUME_TOP)

    def strike(self, k, start, x0, x1, snap):
        """Draw a bolt that falls behind the crest, and move it to the strongest drum hit nearby when ``snap`` is set."""
        if snap:
            first = max(0, self.tick(start - 0.5))
            around = self.rhythm.jolt[first : self.tick(start + 0.5) + 1]
            start = (first + int(np.argmax(around))) / TICKS - 0.05 if around.max() > 0.2 else start
        x = x1 - CX
        height = float(self.blizzard.crest[0, int((x - self.terrain.left) / PLUME_STEP)])
        return start, x, height + 170, lightning_bolt(140 + k, x0, x1, HORIZON - height + 40, HORIZON), 0.03 * (k * 5 % 3)

    def lightning(self, t):
        """Strength, place and drawing of the flash of an instant: a bolt that returns twice and a glow that lingers."""
        for start, x, h, drawing, delay in reversed(self.strikes):
            u = t - start
            if 0 <= u < FLASH_TIME:
                returns = ((0.0, 1.0), (0.11 + delay, 0.55), (0.30 + delay, 0.85))
                level = sum(power * math.exp(-(u - at) / 0.055) for at, power in returns if u >= at)
                return level + 0.20 * math.exp(-u / 0.32) * (1 - u / FLASH_TIME), x, h, drawing
        return 0.0, 0.0, 0.0, None

    def draw(self, t):
        n = self.tick(t)
        camera, storm, drift = self.camera(n), float(self.storm[n]), float(self.drift[n])
        hit = min(float(self.rhythm.kick[n]) * 0.50 + float(self.rhythm.snare[n]) * 0.10, 0.8)
        light = self.level("light", t) * (0.92 + 0.08 * float(self.rhythm.vocals[n]) + 0.10 * hit)
        size, columns = (frame.height, frame.width), self.terrain.field.shape[2]
        colors = torch.from_numpy(blend_colors(COLORS, stage(self.level("storm", t)))).to(DEVICE)
        rig = self.rig.at(n, camera.angle)
        *flash, bolt = self.lightning(t)
        stars = self.sky.stars(t, camera)
        clouds = self.sky.clouds(n, lambda m: self.level("clouds", m / TICKS), self.cloud_drift, self.angles, camera)
        trails = self.trails(t, camera, colors[0][:, None, None])
        plume = self.blizzard.plume(t, drift, storm)
        gusts = self.blizzard.gusts(rig, drift, storm)
        behind, front, soft_flakes, large = self.blizzard.flakes(t, camera.angle, rig, drift, FALL * t, min(self.speed[n], SHARPEST), storm)
        mountains, field = self.terrain.range, self.terrain.field
        img = torch.empty(3, *size, device=DEVICE)
        self.backdrop(
            *size, img, stars.contiguous(), clouds.contiguous(), camera.height, sum(trails).contiguous() if trails else colors, len(trails), colors if bolt is None else bolt, *((1, 1) if bolt is None else bolt.shape), *flash,
            mountains, mountains.shape[1], field, field.shape[1], columns, self.terrain.left, TOP, FIELD_TOP, plume, *plume.shape[1:],
            rig, colors, self.n1, self.n3, *size, float(t), float(light), storm, drift,
        )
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
            *size, output, img, gusts, *gusts.shape[1:], behind, layers if word_rows else colors, word_rows, average, *average_size, shadows, *shadow_size, soft, cast,
            rig, colors, self.n3, *size, float(light), storm, *flash,
        )
        self.firs(
            *size, output, self.trees.table, len(self.trees.table), self.trees.images, rig, colors, self.n1, *size,
            float(light), storm, min(self.speed[n] / 46, 1.2), float(self.sway[n]), flash[0],
        )
        self.veil(*size, output, gusts, *gusts.shape[1:], front, soft_flakes, large, *large.shape[1:], rig, colors, *size, float(light), *flash)
        return self.black_out(output[:3], t, output[3] if word_rows else None)
