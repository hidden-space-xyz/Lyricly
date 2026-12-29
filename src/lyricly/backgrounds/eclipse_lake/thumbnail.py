"""The lake in a thumbnail: the eclipse burns, lightning falls beside it and the title fits inside its disc."""

from ...render import thumbnail
from ...render.sky import lightning_bolt
from ...render.thumbnail import Look
from .composition import WATERLINE
from .scene import Scene

BOLT_SEED, BOLT_PATH, BOLT_AGE = 40, (1560, 1700), 0.02


class Thumbnail(thumbnail.Thumbnail, Scene):
    FIXED_CURVES = {"swell": 1.13, "fire": 1.14, "heat": 0.9445, "silt": 0.86, "clouds": 0.53, "wind": 3.26, "light": 1.21, "zoom": 1.12}
    INK = 1.20, 1.15, 1.06
    WIDTHS = 1180, 960
    LOOK = Look(gain=1.12, contrast=1.10, pivot=0.30)

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        timeline.light_pulses, timeline.light_beams = [], []
        self.bolt = lightning_bolt(BOLT_SEED, *BOLT_PATH, WATERLINE - 24, WATERLINE)

    def draw(self, t):
        self.bolts = [(t - BOLT_AGE, self.bolt)]
        return super().draw(t)
