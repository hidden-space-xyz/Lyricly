"""CUDA kernels that draw the mountains, the trees and the blizzard."""

from functools import partial
from importlib.resources import files

from ....render import kernels
from ..composition import FLOOR, HORIZON, LIGHT_H, LIGHT_X

load = partial(kernels.load, folder=files(__package__), HORIZON=HORIZON, FLOOR=FLOOR, LIGHT_X=LIGHT_X, LIGHT_H=LIGHT_H)
