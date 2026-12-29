"""The mountains in a thumbnail: a blue night with the snow of the blizzard and a bolt on one side of the summit."""

from ...render import thumbnail
from ...render.thumbnail import Look
from .scene import Scene

STORM, SPEED = 0.42, 21.8
BOLT_SEED, BOLT_PATH, BOLT_AGE = 3, (1500, 1470), 0.382


class Thumbnail(thumbnail.Thumbnail, Scene):
    """The flash has almost gone, so that it does not turn the night grey, while the bolt still burns."""

    FIXED_CURVES = {"storm": 0.14, "clouds": 0.52, "light": 0.90}
    INK = 0.60, 0.61, 0.62
    LOOK = Look(gain=1.28, contrast=1.72, pivot=0.25, saturation=1.38)

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.storm[:], self.speed[:] = STORM, SPEED
        self.rig.hold(zoom=1.12, x=-0.88, z=1.76)

    def draw(self, t):
        start, x, h, bolt, delay = self.strike(BOLT_SEED, t - BOLT_AGE, *BOLT_PATH, snap=False)
        self.strikes = [(start, x, h, 1.9 * bolt.clamp(max=2.3) ** 1.9, delay)]
        return super().draw(t)
