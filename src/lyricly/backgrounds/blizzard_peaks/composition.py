"""Where things are in the picture, in units of a 1920x1080 frame."""

HORIZON = 860
FLOOR = 872
WORDS_RADIUS = 640.0
WORDS_END = 1030
SUMMIT = 726.0
LIGHT_X, LIGHT_H = 24.0, 706.0
PIVOT = 330.0
CLEAR_SKY = 0.62


def title_width(tilt):
    """Width that the title can have: the sky when the camera looks above the summit, or the face of the mountain."""
    return 1240 if tilt > CLEAR_SKY else 900
