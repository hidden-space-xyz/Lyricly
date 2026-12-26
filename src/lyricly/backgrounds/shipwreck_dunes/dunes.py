"""The sand: how far each dune has travelled and the maps of the ground, which are drawn again in every frame."""

import numpy as np
import torch

from ...easing import mix, smoothstep
from ...geometry import frame
from ...render.core import DEVICE
from .plan import MAP_COLUMNS, MAP_ROWS

CREEP = 0.036
TALL = 7.4
RIPPLES = 1024
RIPPLES_ACROSS = 128
FULL, STRANDED, EMPTY = 3.2, 0.95, 0.10


def ripple_texture():
    """A tile with the ripples that the wind draws on the sand: bands across the wind that join and split."""
    g = torch.Generator().manual_seed(83)
    f = torch.fft.fftfreq(RIPPLES) * RIPPLES
    along, across = f[None, :], f[:, None]
    band = torch.exp(-(((along.abs() - RIPPLES_ACROSS) / (0.17 * RIPPLES_ACROSS)) ** 2) - (across / (0.24 * RIPPLES_ACROSS)) ** 2)
    waves = torch.fft.ifft2(torch.fft.fft2(torch.randn(RIPPLES, RIPPLES, generator=g)) * band).real
    waves = torch.tanh(1.1 * waves / waves.std())
    return torch.nn.functional.pad(waves[None, None], (0, 1, 0, 1), mode="circular")[0, 0].contiguous().to(DEVICE)


class Dunes:
    """The ground of an instant, over a map that is finer the closer it is to the camera."""

    def __init__(self, raise_ground, lighten, skim, wind, ticks):
        self.raise_ground, self.lighten, self.skim = raise_ground, lighten, skim
        self.advance = np.cumsum(CREEP * wind) / ticks
        self.ripples = ripple_texture()
        self.light_size = 1024 if frame.density <= 1 else 1536

    def state(self, n, crest, over, mounds=()):
        """Numbers that shape the ground; ``over`` is where the crest of the dune is when it covers the ship."""
        passed = max(crest - over, 0.0)
        tall = TALL * mix(1.0, 0.24, smoothstep(0.0, 27.0, passed))
        level = mix(FULL, EMPTY, smoothstep(7.0, 29.0, passed)) if passed else STRANDED
        numbers = [float(self.advance[n]), crest, tall, level, min(level, 0.1) - 0.8, 0, 0, 0]
        for mound in mounds:
            numbers += mound
        return torch.tensor(numbers, device=DEVICE, dtype=torch.float32)

    def survey(self, hull, pose, state):
        """Heights of the ground, light of the moon and of the sky on it, and the air that skims over the crests."""
        ground = torch.empty(MAP_ROWS, MAP_COLUMNS, device=DEVICE)
        self.raise_ground(MAP_ROWS, MAP_COLUMNS, ground, hull, pose, state, MAP_ROWS, MAP_COLUMNS)
        size = self.light_size, self.light_size
        lights, crests = torch.empty(2, *size, device=DEVICE), torch.empty(MAP_ROWS // 2, MAP_COLUMNS // 2, device=DEVICE)
        self.lighten(*size, lights, ground, *size)
        self.skim(*crests.shape, crests, ground, *crests.shape)
        return ground, lights, crests
