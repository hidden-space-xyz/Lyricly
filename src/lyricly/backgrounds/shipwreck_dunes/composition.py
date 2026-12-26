"""Where things are in the picture, in units of a 1920x1080 frame, and in the desert, in metres."""

HORIZON = 806
FLOOR = 694
WORDS_RADIUS = 624.0
WORDS_END = 1000
LIGHT_X, LIGHT_H = -650.0, 548.0
DISC = 37.0
PIVOT = 480.0
EYE = 2.5


def title_width(tilt):
    """Width that the title can have, which is the same at any tilt because nothing rises above the dunes."""
    return 1240
