"""Shapes of the frame that the words can fill.

A shape has the height ``floor`` of the frame on which the rows are piled up, its ``height`` and its ``half_width``
from the centre of the frame, and ``contains`` tells which points are inside.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HalfDisc:
    """The upper half of a disc that rests on ``floor``."""

    floor: float
    radius: float

    @property
    def height(self):
        return self.radius

    @property
    def half_width(self):
        return self.radius

    def contains(self, x, h, margin):
        """Tell which points, at ``x`` from the centre and ``h`` above the floor, are ``margin`` away from the border."""
        return x**2 + h**2 < (self.radius - margin) ** 2
