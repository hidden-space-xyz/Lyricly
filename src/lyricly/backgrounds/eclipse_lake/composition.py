"""Where things are in the picture, in units of a 1920x1080 frame."""

WATERLINE = 680
DISC_RADIUS = 575.0
CLEAR_SKY = 0.45


def title_width(tilt):
    """Width that the title can have: the sky when the camera looks above the disc, or the inside of the disc."""
    return 1240 if tilt > CLEAR_SKY else 940
