"""CUDA kernels that draw the dunes, the ship and the sand in the air.

``CLEAR_OF_HULL`` is how many metres above the gunwale a kernel stops looking at the planks one by one. Only what is drawn
takes that shortcut: the simulation of the loose pieces always looks at the whole ship.
"""

from functools import partial
from importlib.resources import files

from ....render import kernels
from ..composition import DISC, EYE, FLOOR, HORIZON, LIGHT_H, LIGHT_X, PIVOT, WORDS_END
from ..plan import CONSTANTS

FAR = 1e9
load = partial(
    kernels.load, folder=files(__package__), include=("view", "relief", "ship", "dunes"),
    HORIZON=HORIZON, PIVOT=PIVOT, FLOOR=FLOOR, WORDS_END=WORDS_END, LIGHT_X=LIGHT_X, LIGHT_H=LIGHT_H, DISC=DISC, EYE=EYE, CLEAR_OF_HULL=FAR, **CONSTANTS,
)
