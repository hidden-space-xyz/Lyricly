"""CUDA kernels that draw the dunes, the ship and the sand in the air."""

from functools import partial
from importlib.resources import files

from ....render import kernels
from ..composition import EYE, FLOOR, HORIZON, LIGHT_H, LIGHT_X, PIVOT, WORDS_END
from ..plan import CONSTANTS

load = partial(
    kernels.load, folder=files(__package__), include=("view", "relief", "ship", "dunes"),
    HORIZON=HORIZON, PIVOT=PIVOT, FLOOR=FLOOR, WORDS_END=WORDS_END, LIGHT_X=LIGHT_X, LIGHT_H=LIGHT_H, EYE=EYE, **CONSTANTS,
)
