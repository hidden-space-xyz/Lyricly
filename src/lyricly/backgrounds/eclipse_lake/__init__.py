"""A total eclipse over a lake, whose light, weather and water follow the intensity of the song."""

from ...text.area import HalfDisc
from .composition import DISC_RADIUS, WATERLINE
from .timeline import Timeline

__all__ = ["AREA", "Timeline"]

AREA = HalfDisc(WATERLINE, DISC_RADIUS)
