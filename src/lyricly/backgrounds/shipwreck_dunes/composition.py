"""Where things are in the picture, in units of a 1920x1080 frame, and in the desert, in metres."""

from dataclasses import dataclass

HORIZON = 806
FLOOR = 694
WORDS_RADIUS = 624.0
WORDS_END = 1000
PIVOT = 480.0
EYE = 2.5


@dataclass(frozen=True)
class Moon:
    """The Moon: its place, its radius and how it shines.

    ``phase`` and ``sun`` are the degrees from which the Sun lights it, from one side and from above. The disc has the
    brightness ``light`` and the colour ``tint``, mixed with that of the air when ``purity`` is less than 1. ``halo`` is
    the strength of the glow around it, from the closest to the widest.
    """

    x: float = -650.0
    height: float = 548.0
    radius: float = 37.0
    phase: float = 35.0
    sun: float = 14.0
    light: float = 1.55
    tint: tuple = (1.02, 1.00, 0.95)
    purity: float = 0.65
    halo: tuple = (0.24, 0.145, 0.080, 0.030)

    @property
    def constants(self):
        """What the kernels need to know about it."""
        colors = {f"DISC_{channel}": value for channel, value in zip("RGB", self.tint)}
        glows = {f"HALO_{k}": value for k, value in enumerate(self.halo)}
        return dict(LIGHT_X=self.x, LIGHT_H=self.height, DISC=self.radius, DISC_LIGHT=self.light, DISC_PURITY=self.purity) | colors | glows


def title_width(tilt):
    """Width that the title can have, which is the same at any tilt because nothing rises above the dunes."""
    return 1240
