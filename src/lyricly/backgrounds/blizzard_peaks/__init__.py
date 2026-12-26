"""A summit in the snow at night, whose blizzard grows with the intensity of the song."""

from ...text.area import HalfDisc
from .composition import FLOOR, WORDS_RADIUS
from .timeline import Timeline

__all__ = ["AREA", "Timeline"]

AREA = HalfDisc(FLOOR, WORDS_RADIUS)
