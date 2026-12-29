"""The desert in a thumbnail: a huge Moon over the title and what is left of the ship under it, in the ochre of a storm."""

from ...easing import mix
from ...geometry import TICKS
from ...render import thumbnail
from ...render.core import color
from ...render.thumbnail import Look, luminance
from .composition import Moon
from .scene import Scene

STORM, FLOW = 0.50, 0.70
WRECKED = 0.66


class Thumbnail(thumbnail.Thumbnail, Scene):
    """The colours are the ones of a storm, but the air is clear enough to see the ship."""

    FIXED_CURVES = {"storm": 0.92, "clouds": 0.0, "light": 1.1, "trickle": 0.63}
    TILT = 0.078
    INK = 0.294, 0.291, 0.282
    LOOK = Look(gain=3.3, contrast=1.45, pivot=0.26, saturation=1.35, shadows=(0.96, 0.99, 1.08), lights=(1.08, 1.00, 0.86), split=0.08)
    MOON = Moon(0.0, 572.0, 245.0, phase=8.0, sun=5.6, light=0.326, tint=(1.44, 0.96, 0.54), purity=0.90, halo=(0.050, 0.090, 0.090, 0.032))

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.storm[:], self.flow[:] = STORM, FLOW
        self.rig.hold(zoom=1.07, x=1.5, z=1.6)
        self.samples = 4

    def moment(self):
        """The ship has lost most of its planks and the mast still stands."""
        return next(k / TICKS for k in range(self.ticks) if self.level("damage", k / TICKS) >= WRECKED)

    def soften(self, glow):
        """Take most of the colour of the Moon away from its glow, which would stain the mast red."""
        return mix(glow, color(1.06, 0.99, 0.90) * luminance(glow), 0.85) * 0.55
