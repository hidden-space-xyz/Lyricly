"""The sand in the air: clouds of dust, grains at every distance and the threads that pour from the ship."""

import math

import torch

from ...geometry import frame, H, W
from ...render.core import DEVICE, gaussian_blur, noise3d, wrap3d
from .kernels import load

STORM_STEP = 4
SHUTTER = 0.0050
WORDS_DEPTH = 13.0
BOXES = ((5.0, 60000), (13.0, 260000), (34.0, 420000))
THREAD = 4200


class Storm:
    """``drift`` is how far the wind has carried the sand, in metres."""

    def __init__(self, n1, spouts):
        self.n1, self.shape = n1, wrap3d(noise3d(41, 96, 2.5, 1.6))
        self.march_kernel, self.grains_kernel, self.pour_kernel = load("storm", "march", "grains", "pour", SHAPE_SIZE=self.shape.shape[-1] - 1, SHUTTER=SHUTTER, WORDS_DEPTH=WORDS_DEPTH)
        g = torch.Generator().manual_seed(77)
        self.seeds = torch.rand(sum(count for _, count in BOXES), 6, generator=g).to(DEVICE)
        self.threads = THREAD * spouts

    def dust(self, depth, rig, drift, storm):
        """Light, ambient light and transmittance of the dust behind the words, and opacity of the one in front of them."""
        size = H // STORM_STEP, W // STORM_STEP
        output = torch.empty(4, *size, device=DEVICE)
        self.march_kernel(*size, output, self.shape, depth, *depth.shape, rig, *size, drift, storm)
        return gaussian_blur(output, 1.5, 1.5, density=1)

    def grains(self, t, angle, rig, depth, ground, drift, speed, storm, spouts):
        """Grains behind the words, in front of them and near the camera."""
        size = frame.height, frame.width
        canvas = torch.zeros(3, *size, device=DEVICE)
        cosine, sine, first = math.cos(angle), math.sin(angle), 0
        for box, count in BOXES:
            self.grains_kernel.scatter(count, canvas, self.seeds, self.n1, depth, ground, first, count, *size, box, drift, speed, storm, cosine, sine, float(t), rig)
            first += count
        self.pour_kernel.scatter(self.threads, canvas, self.seeds, spouts, THREAD, self.threads, depth, ground, *size, float(t), speed, cosine, sine, rig)
        behind, front, near = gaussian_blur(canvas, 0.5, 0.5).unbind()
        return behind.contiguous(), front.contiguous(), gaussian_blur(near[None], 1.1, 1.1)
