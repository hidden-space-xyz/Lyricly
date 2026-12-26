"""A wooden ship stranded among dunes at night, which the wind and the sandstorms take apart plank by plank."""

from ...text.area import HalfDisc
from .composition import FLOOR, WORDS_RADIUS
from .timeline import Timeline

__all__ = ["AREA", "SWAPS", "Timeline"]

AREA = HalfDisc(FLOOR, WORDS_RADIUS)
SWAPS = {"burst": "sand"}
