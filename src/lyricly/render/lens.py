"""The camera that films the picture: its motion, the heat haze and the development of the image."""

import math

import torch

from ..geometry import frame
from .core import color, DEVICE, downsample, gaussian_blur
from .kernels import load


class Lens:
    """The last steps of every frame, whatever the background."""

    def __init__(self, n3, horizon):
        self.n3, self.steady = n3, False
        self.shake_kernel, self.develop_kernel, self.develop_deep_kernel = load("lens", "shake", "develop", "develop_deep", HORIZON=horizon)

    def shake(self, img, t, tremor, haze, rise):
        """Handheld motion, with a ``tremor`` and a ``haze`` of hot air above the horizon that has climbed ``rise``, unless the lens is ``steady``."""
        if self.steady:
            return img
        g = 2 * math.pi * t
        ox = 2.6 * math.sin(t * 0.31) + 1.3 * math.sin(t * 0.73 + 1.1) + tremor * (2.7 * math.sin(7.3 * g) + 1.6 * math.sin(11.9 * g + 1.3))
        oy = 1.8 * math.sin(t * 0.27 + 0.6) + 0.9 * math.sin(t * 0.61) + tremor * (2.3 * math.sin(8.1 * g + 0.7) + 1.4 * math.sin(13.1 * g))
        tilt = 0.0007 * math.sin(t * 0.19) + tremor * 0.0009 * math.sin(5.3 * g)
        output = torch.empty_like(img)
        self.shake_kernel(frame.height, frame.width, output, img, self.n3, frame.height, frame.width, ox, oy, tilt, float(haze), float(rise))
        return output

    def develop(self, img, exposure, deep=False, soften=None):
        """Glow, vignette, tone mapping, grain and conversion to 8-bit RGB or, when it is ``deep``, to 10-bit P010 video.

        ``soften`` is a function that changes the light of the glow.
        """
        small = downsample(img, 4)
        bright = (small - 0.75).clamp(min=0)
        bright = bright / (1 + 0.10 * bright)
        tiny = downsample(bright, 4)
        halo = gaussian_blur(bright, 3.5, 3.5) * 0.15 + gaussian_blur(bright, 12, 12) * 0.095
        wide = gaussian_blur(tiny, 11, 11) * color(1.12, 0.96, 0.86) * 0.085
        streak = gaussian_blur((tiny - 1.6).clamp(min=0), 34, 0.7) * color(0.45, 0.72, 1.15) * 0.055
        wide = wide + streak
        if soften:
            halo, wide = soften(halo), soften(wide)
        size = frame.height, frame.width
        grain = torch.randn(1, *size, device=DEVICE)
        if deep:
            output = torch.empty(3 * frame.height // 2, frame.width, dtype=torch.uint16, device=DEVICE)
            develop, area, dither = self.develop_deep_kernel, (frame.height // 2, frame.width // 2), torch.rand(output.shape, device=DEVICE)
        else:
            output = torch.empty(*size, 3, dtype=torch.uint8, device=DEVICE)
            develop, area, dither = self.develop_kernel, size, torch.rand(3, *size, device=DEVICE)
        develop(*area, output, img, halo, *halo.shape[1:], wide, *wide.shape[1:], grain, dither, *size, float(exposure))
        return output
