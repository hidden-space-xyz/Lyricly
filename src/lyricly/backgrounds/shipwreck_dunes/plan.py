"""Measures of the ship and of the maps of the ground, shared by Python and the kernels.

The ship has its own axes, in metres: ``a`` runs along the keel towards the bow, ``b`` across the deck and ``c`` up
from the keel. The planks of its hull are laid in rows, called strakes, and those of its deck in rows along the keel;
each row has several pieces.
"""

import math

HALF, DEPTH, BEAM = 12.5, 3.7, 3.6
SIDES, STRAKES, PIECES = 2, 13, 8
PLANK = 4.2
DECK_ROWS, DECK_PIECES, DECK_WIDTH, DECK_DROP = 12, 8, 0.58, 0.78
RIBS, RIB_GAP = 44, 0.62
SHELL = 0.075
PLACE = (2.7, -1.15, 26.5)
YAW, TRIM = -15.0, 4.0
MAST_A, MAST_TOP = 3.4, 8.9
HULL_ROWS, HULL_COLUMNS = 160, 560
HULL_LEFT, HULL_BASE = -14.0, -0.4
HULL_STEP, HULL_RISE = 0.05, 0.034
MAP_ROWS, MAP_COLUMNS = 2048, 2048
NEAREST, SHIFT, FARTHEST, REACH = 3.0, 6.0, 4200.0, 1.15
CONSTANTS = dict(
    HALF=HALF, DEPTH=DEPTH, BEAM=BEAM, SIDES=SIDES, STRAKES=STRAKES, PIECES=PIECES, PLANK=PLANK, MAST_A=MAST_A, MAST_TOP=MAST_TOP,
    DECK_ROWS=DECK_ROWS, DECK_PIECES=DECK_PIECES, DECK_WIDTH=DECK_WIDTH, DECK_DROP=DECK_DROP, RIBS=RIBS, RIB_GAP=RIB_GAP, SHELL=SHELL,
    HULL_ROWS=HULL_ROWS, HULL_COLUMNS=HULL_COLUMNS, HULL_LEFT=HULL_LEFT, HULL_BASE=HULL_BASE, HULL_STEP=HULL_STEP, HULL_RISE=HULL_RISE,
    MAP_ROWS=MAP_ROWS, MAP_COLUMNS=MAP_COLUMNS, NEAREST=NEAREST, SHIFT=SHIFT, REACH=REACH, DECADES=math.log(FARTHEST / NEAREST),
)


def axes(heel, trim=TRIM):
    """Rows of the rotation that turns the axes of the desert (right, up and away) into the ones of the ship.

    ``heel`` says how many degrees it leans towards the camera, and ``trim`` how much its bow is raised.
    """
    yaw, heel, trim = (math.radians(angle) for angle in (YAW, heel, trim))
    along = (math.cos(trim) * math.cos(yaw), math.sin(trim), math.cos(trim) * math.sin(yaw))
    level = (-math.sin(yaw), 0.0, math.cos(yaw))
    upright = tuple(along[(k + 2) % 3] * level[(k + 1) % 3] - along[(k + 1) % 3] * level[(k + 2) % 3] for k in range(3))
    upright = tuple(math.copysign(1.0, upright[1]) * value for value in upright)
    across = tuple(math.cos(heel) * u + math.sin(heel) * v for u, v in zip(level, upright))
    up = tuple(math.cos(heel) * v - math.sin(heel) * u for u, v in zip(level, upright))
    return along, across, up
