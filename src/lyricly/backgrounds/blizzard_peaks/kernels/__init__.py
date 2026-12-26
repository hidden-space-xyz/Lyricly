"""CUDA kernels that draw the mountains, the trees and the blizzard."""

from functools import partial
from importlib.resources import files

from ....render import kernels
from ..composition import FLOOR, HORIZON, LIGHT_H, LIGHT_X, PIVOT, WORDS_END

load = partial(kernels.load, folder=files(__package__), include=("view",), HORIZON=HORIZON, PIVOT=PIVOT, FLOOR=FLOOR, WORDS_END=WORDS_END, LIGHT_X=LIGHT_X, LIGHT_H=LIGHT_H)
