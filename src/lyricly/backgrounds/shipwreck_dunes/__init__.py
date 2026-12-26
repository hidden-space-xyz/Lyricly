"""A wooden ship stranded among dunes at night, that a sandstorm takes apart and a dune buries and gives back."""

from ...text.area import HalfDisc
from .composition import FLOOR, WORDS_RADIUS
from .timeline import Timeline

__all__ = ["AREA", "SWAPS", "Timeline"]

AREA = HalfDisc(FLOOR, WORDS_RADIUS)
SWAPS = {"burst": "sand"}
