"""The blizzard: snow blown off the crests, gusts of powder and flakes at every distance."""

import math

import torch
import torch.nn.functional as F

from ...geometry import frame, H, W
from ...render.core import DEVICE, gaussian_blur, noise3d, wrap3d
from .kernels import load
from .terrain import FIELD_TOP, TOP

STORM_STEP = 4
PLUME_STEP = 3.0
PLUME_TOP = 1020.0
SHUTTER = 0.0046
WORDS_DEPTH = 13.0
BOXES = ((2.8, 8000), (7.5, 56000), (21.0, 340000), (60.0, 800000))


class Blizzard:
    """Snow in the air. ``drift`` is how far the wind has carried it and ``fallen`` how far it has come down, in metres."""

    def __init__(self, n1, n3, terrain):
        self.n1, self.n3, self.terrain = n1, n3, terrain
        self.shape = wrap3d(noise3d(41, 96, 2.5, 1.6))
        self.march_kernel, self.plume_kernel, self.flakes_kernel = load(
            "storm", "march", "plume", "flakes", SHAPE_SIZE=self.shape.shape[-1] - 1, PLUME_STEP=PLUME_STEP, PLUME_TOP=PLUME_TOP, SHUTTER=SHUTTER, WORDS_DEPTH=WORDS_DEPTH
        )
        self.find_crest()
        g = torch.Generator().manual_seed(77)
        self.seeds = torch.rand(sum(count for _, count in BOXES), 6, generator=g).to(DEVICE)

    def find_crest(self):
        """Follow the outline of the mountains against the sky, and how much each point stands out."""
        cover = self.terrain.range[0]
        columns = math.ceil(2 * abs(self.terrain.left) / PLUME_STEP)
        crest = TOP - (cover > 0.5).float().argmax(0) / frame.density
        self.crest = F.interpolate(crest[None, None], columns, mode="linear", align_corners=False)[0].contiguous()
        around = gaussian_blur(self.crest[None], 170 / PLUME_STEP, 0.1, density=1)[0]
        self.source = (0.16 + ((self.crest - around) / 95).clamp(0, 1.5)).contiguous()

    def plume(self, t, drift, storm):
        """Snow that the wind tears off the crests."""
        size = math.ceil(PLUME_TOP / PLUME_STEP), self.crest.shape[-1]
        output = torch.empty(1, *size, device=DEVICE)
        self.plume_kernel(*size, output, self.crest, self.source, self.n1, self.n3, *size, float(t), float(drift), float(storm))
        return gaussian_blur(output, 0.8, 0.8, density=1)

    def gusts(self, rig, drift, storm):
        """Light, ambient light and transmittance of the powder behind the words, and opacity of the one in front of them."""
        size = H // STORM_STEP, W // STORM_STEP
        output = torch.empty(4, *size, device=DEVICE)
        mountains, field = self.terrain.range, self.terrain.field
        self.march_kernel(
            *size, output, self.shape, mountains, mountains.shape[1], field, field.shape[1], field.shape[2], self.terrain.left, TOP, FIELD_TOP, rig, *size, float(drift), float(storm)
        )
        return gaussian_blur(output, 1.5, 1.5, density=1)

    def flakes(self, t, angle, rig, drift, fallen, speed, storm):
        """Flakes behind the words, in front of them, near the camera and out of focus."""
        size, small = (frame.height, frame.width), (frame.height // 4, frame.width // 4)
        canvas, large = torch.zeros(3, *size, device=DEVICE), torch.zeros(1, *small, device=DEVICE)
        first = 0
        for box, count in BOXES:
            self.flakes_kernel.scatter(
                count, canvas, large, self.seeds, self.n1, first, count, *size, *small, box, float(drift), float(fallen), float(speed), float(storm), math.cos(angle), math.sin(angle), float(t), rig
            )
            first += count
        behind, front = gaussian_blur(canvas[:2], 0.55, 0.55).unbind()
        return behind.contiguous(), front.contiguous(), gaussian_blur(canvas[2:], 1.25, 1.25), gaussian_blur(large, 1.3, 1.3, density=frame.density)
