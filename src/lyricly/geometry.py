"""Composition of the picture, and the size and rate that it is drawn at.

Every position and length of the composition is measured in units of a 1920x1080 frame. ``frame`` says how
many pixels each of those units takes, so that the same picture can be drawn at any resolution. The curves of
the timeline always have ``TICKS`` samples per second, whatever the frame rate of the video.
"""

import math

W, H = 1920, 1080
CX = W / 2
WATERLINE = 680
DISC_RADIUS = 575.0
FOCAL = 1100.0
TICKS = 60

RESOLUTIONS = {"720p": 720, "1080p": 1080, "1440p": 1440, "4k": 2160}
FRAME_RATES = (60, 30)


class Frame:
    """Size in pixels and frames per second of the video that this process draws."""

    def __init__(self):
        self.configure("1080p", 60)

    def configure(self, resolution, fps):
        """Choose the resolution, by name, and the frame rate."""
        self.resolution, self.fps = resolution, fps
        self.height = RESOLUTIONS[resolution]
        self.density = self.height / H
        self.width = round(W * self.density)
        self.waterline = self.rows_above(WATERLINE)

    def rows_above(self, y):
        """Rows of pixels whose centre is above the height ``y`` of the frame."""
        return min(self.height, math.ceil(y * self.density - 0.5))

    def pixels(self, length):
        """Convert a length to whole pixels."""
        return round(length * self.density)


frame = Frame()
