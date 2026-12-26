"""The sand: how far each dune has travelled and the maps of the ground, which are drawn again in every frame."""

import numpy as np
import torch

from ...easing import mix, smoothstep
from ...geometry import frame
from ...render.core import DEVICE
from .plan import MAP_COLUMNS, MAP_ROWS
from .texture import ripples, speckle

CREEP = 0.014
TALL, YOUNG = 11.5, 0.35
ENTERS, LEAVES = -78.0, 74.0
GATHERED = 900.0
EMPTY, FULL = -0.9, 0.75


class Dunes:
    """The ground of an instant, over a map that is finer the closer it is to the camera."""

    def __init__(self, raise_ground, lighten, skim, wind, run, ticks):
        self.raise_ground, self.lighten, self.skim = raise_ground, lighten, skim
        self.advance = np.cumsum(CREEP * wind) / ticks
        self.run = run
        self.ripples, self.speckle = ripples(), speckle()
        self.light_size = 1024 if frame.density <= 1 else 1536

    def numbers(self, n, mounds=()):
        """What shapes the ground at a sample of the curves, as ``sand`` reads it in ``dunes.cu``.

        The great dune is born low, crosses the picture behind the ship while the song lasts, as fast as the wind that
        carries its sand, and grows on the way. The more sand has run over the ground, the more of it has gathered
        against the ship and inside it.
        """
        gone, gathered = float(self.run[n] / self.run[-1]), 1 - float(np.exp(-self.run[n] / GATHERED))
        crest, level = mix(ENTERS, LEAVES, gone), mix(EMPTY, FULL, gathered)
        numbers = [float(self.advance[n]), crest, TALL * mix(YOUNG, 1.0, smoothstep(0.0, 0.6, gone)), level, level - 1.0, gathered, float(self.run[n]), 0]
        for mound in mounds:
            numbers += mound
        return numbers

    def state(self, n, mounds=()):
        """The same numbers, ready for the kernels."""
        return torch.tensor(self.numbers(n, mounds), device=DEVICE, dtype=torch.float32)

    def survey(self, hull, pose, state):
        """Heights of the ground, light of the moon and of the sky on it, and the air that skims over the crests."""
        ground = torch.empty(MAP_ROWS, MAP_COLUMNS, device=DEVICE)
        self.raise_ground(MAP_ROWS, MAP_COLUMNS, ground, hull, pose, state, MAP_ROWS, MAP_COLUMNS)
        size = self.light_size, self.light_size
        lights, crests = torch.empty(2, *size, device=DEVICE), torch.empty(MAP_ROWS // 2, MAP_COLUMNS // 2, device=DEVICE)
        self.lighten(*size, lights, ground, *size)
        self.skim(*crests.shape, crests, ground, *crests.shape)
        return ground, lights, crests
