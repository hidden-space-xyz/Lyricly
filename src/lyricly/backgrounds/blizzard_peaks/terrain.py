"""The mountains and the snow at their feet, surveyed once because the camera never leaves its place."""

import math

import torch

from ...geometry import CX, frame
from ...render.core import DEVICE, gaussian_blur
from .composition import SUMMIT
from .kernels import load

CELLS = 4096
CELL = 4.9
NEAR = 4200.0
GROUND = -620.0
LONG_FOCAL = 2400.0
SUMMIT_DISTANCE = 12500.0
SIDE = 1.22
TOP = SUMMIT + 60
BOTTOM = -250.0
FIELD_TOP = 80.0
BAND = 96
KEY = (0.10, 0.44, 0.89)
FILL = (-0.80, 0.52, 0.10)
PEAKS = (
    (0, SUMMIT_DISTANCE, SUMMIT / LONG_FOCAL * SUMMIT_DISTANCE - 260, 1.02, 4700, 0.35),
    (-5300, 14200, 2750, 0.95, 3600, 1.10),
    (5600, 13600, 2500, 0.92, 3600, 2.20),
    (-2900, 16800, 3300, 0.90, 4200, 0.70),
    (3300, 17800, 3500, 0.90, 4200, 1.70),
    (-8200, 11800, 2100, 0.85, 3200, 0.20),
    (8300, 11200, 1900, 0.85, 3200, 0.90),
)


def unit(vector):
    n = math.sqrt(sum(v * v for v in vector))
    return tuple(v / n for v in vector)


class Terrain:
    """What the camera sees of the ground, over a plane that is wider than the frame.

    ``range`` has the mountains and ``field`` the snow in front of them: the coverage, the light that comes from behind
    the summit, the light of the open sky from one side, the ambient light, the logarithm of the distance in metres and,
    only in the mountains, how much of the ground is snow and not rock.
    """

    def __init__(self, n1, n3):
        rise, light, survey = load("terrain", "rise", "light", "survey", include=("view", "relief"), CELL=CELL, NEAR=NEAR, GROUND=GROUND, LONG_FOCAL=LONG_FOCAL, SUMMIT_DISTANCE=SUMMIT_DISTANCE)
        peaks = torch.tensor(PEAKS, device=DEVICE, dtype=torch.float32)
        heights, lights = torch.empty(CELLS, CELLS, device=DEVICE), torch.empty(3, CELLS, CELLS, device=DEVICE)
        rise(CELLS, CELLS, heights, peaks, len(PEAKS), 0, CELLS, CELLS)
        heights = gaussian_blur(heights[None], 1.1, 1.1, density=1)[0]
        key, fill = unit(KEY), unit(FILL)
        light(CELLS, CELLS, lights, heights, 0, CELLS, CELLS, *key, *fill)
        self.left = -CX * SIDE
        columns, grid = frame.pixels(2 * CX * SIDE), 3 if frame.density <= 1 else 2
        views = []
        for near, top, planes in ((0, TOP, 6), (1, FIELD_TOP, 5)):
            rows = frame.pixels(top - BOTTOM)
            layers = torch.empty(planes, rows, columns, device=DEVICE)
            for first in range(0, rows, BAND):
                band = min(BAND, rows - first)
                survey(band, columns, layers, heights, lights, CELLS, n1, n3, near, first, band, rows, columns, self.left, top, grid, *key, *fill)
            views.append(layers)
        self.range, self.field = views
        torch.cuda.synchronize()
