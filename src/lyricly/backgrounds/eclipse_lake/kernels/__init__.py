"""CUDA kernels that draw the eclipse, the shore and the water."""

from functools import partial
from importlib.resources import files

from ....render import kernels
from ..composition import DISC_RADIUS, WATERLINE

load = partial(kernels.load, folder=files(__package__), WATERLINE=WATERLINE, DISC_RADIUS=DISC_RADIUS)
