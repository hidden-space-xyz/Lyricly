"""The sand in the air: clouds of dust, grains at every distance and the threads that pour from the ship."""

import math

import torch

from ...geometry import frame, H, W
from ...render.core import DEVICE, gaussian_blur, noise3d, wrap3d
from .kernels import load

STORM_STEP = 4
SHUTTER = 0.0040
WORDS_DEPTH = 13.0
BOXES = ((5.0, 60000), (13.0, 260000), (34.0, 420000))
THREAD = 4200
SPLINTERS, SPRAY = 90, 1400
SMOKE, LIT = 1.05, 2.5


class Storm:
    """``drift`` is how far the wind has carried the sand, in metres."""

    def __init__(self, n1, spouts):
        self.n1, self.shape = n1, wrap3d(noise3d(41, 96, 2.5, 1.6))
        self.march_kernel, self.smoke_kernel, self.grains_kernel, self.pour_kernel, self.splinters_kernel, self.splash_kernel = load("storm", "march", "smoke", "grains", "pour", "splinters", "splash", SHAPE_SIZE=self.shape.shape[-1] - 1, SHUTTER=SHUTTER, WORDS_DEPTH=WORDS_DEPTH)
        g = torch.Generator().manual_seed(77)
        self.seeds = torch.rand(sum(count for _, count in BOXES), 6, generator=g).to(DEVICE)
        self.threads = THREAD * spouts

    def dust(self, t, depth, ground, crests, rig, drift, run, flow, storm):
        """Light, ambient light and transmittance of the dust behind the words, and opacity of the one in front of them.

        Besides the clouds of the storm, it has the sand that the wind blows off the crests of the dunes.
        """
        size = H // STORM_STEP, W // STORM_STEP
        output = torch.empty(4, *size, device=DEVICE)
        self.march_kernel(*size, output, self.shape, depth, *depth.shape, rig, *size, drift, storm)
        output = gaussian_blur(output, 1.5, 1.5, density=1)
        if flow > 0.02:
            plume = torch.empty(1, *size, device=DEVICE)
            self.smoke_kernel(*size, plume, depth, *depth.shape, ground, crests, self.n1, rig, *size, run, float(t))
            shown = output[2] * (1 - torch.exp(-SMOKE * flow * gaussian_blur(plume, 1.7, 1.7, density=1)[0]))
            output[0] += LIT * shown
            output[1] += 0.85 * shown
            output[2] -= shown
        return output

    def grains(self, t, angle, rig, depth, ground, run, pace, flow, speed, storm, spouts, breaks, broken, blows, struck):
        """Grains behind the words, in front of them and near the camera.

        Close to the ground the sand runs at its own ``pace``, in metres per second, and has gone ``run`` metres.
        ``flow`` is how much of it there is, and ``speed`` that of the wind higher up. ``breaks`` says where wood has just
        been broken, and splinters jump, and ``blows`` where it has hit the sand.
        """
        size = frame.height, frame.width
        canvas = torch.zeros(3, *size, device=DEVICE)
        cosine, sine, first = math.cos(angle), math.sin(angle), 0
        for box, count in BOXES:
            self.grains_kernel.scatter(count, canvas, self.seeds, self.n1, depth, ground, first, count, *size, box, run, pace, flow, storm, cosine, sine, float(t), rig)
            first += count
        self.pour_kernel.scatter(self.threads, canvas, self.seeds, spouts, THREAD, self.threads, depth, ground, *size, float(t), speed, cosine, sine, rig)
        if broken:
            self.splinters_kernel.scatter(broken * SPLINTERS, canvas, self.seeds, breaks, SPLINTERS, broken * SPLINTERS, depth, ground, *size, speed, cosine, sine, rig)
        if struck:
            self.splash_kernel.scatter(struck * SPRAY, canvas, self.seeds, blows, SPRAY, struck * SPRAY, depth, ground, *size, speed, cosine, sine, rig)
        behind, front, near = gaussian_blur(canvas, 0.5, 0.5).unbind()
        return behind.contiguous(), front.contiguous(), gaussian_blur(near[None], 1.1, 1.1)
