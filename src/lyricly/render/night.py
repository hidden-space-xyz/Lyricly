"""What the backgrounds under a night sky share: the stars, the title and the camera that looks up at them."""

import numpy as np

from ..easing import mix, smoothstep
from ..geometry import TICKS
from .core import Camera, direction
from .scene import Scene
from .sky import Sky
from .title import Title


def blend_colors(table, heat):
    """Blend the soft, normal, intense and very intense colours of a table; one row for each of its entries."""
    soft, normal, intense, extreme = np.moveaxis(np.array(list(table.values()), dtype=np.float32), 1, 0)
    warm = mix(mix(soft, normal, smoothstep(0.0, 0.40, heat)), intense, smoothstep(0.40, 0.78, heat))
    return mix(warm, extreme, smoothstep(0.89, 1.0, heat))


class NightScene(Scene):
    """A scene whose timeline is a ``NightTimeline``.

    ``TITLE_WIDTH`` is a function that tells how wide the title can be with the tilt that the camera has.
    """

    TITLE_WIDTH = None

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.sky = Sky(self.n1, self.n3, self.HORIZON)
        self.titles = [
            Title(project.title, timeline.title_star(start), end, timeline.tilt_at, self.HORIZON, self.TITLE_WIDTH, self.n1, self.n3) for start, end in timeline.title
        ]
        self.angles = np.array([timeline.tilt_at(k / TICKS) for k in range(self.ticks)])
        self.still_camera = Camera(0.0, self.HORIZON)

    def reset(self):
        self.sky.cloud_keys = {}

    def camera(self, n):
        """Camera at a position of the curves; it is always ``still_camera`` while it does not tilt."""
        return Camera(float(self.angles[n]), self.HORIZON) if self.angles[n] else self.still_camera

    def trails(self, t, camera, tone):
        """Light of the shooting stars and of the title above the horizon."""
        tilt = self.timeline.tilt_at
        trails = [
            self.sky.shooting_star((t - t0) / duration, direction(x0, h0, tilt(t0)), direction(x1, h1, tilt(t0 + duration)), tail, camera)
            for t0, x0, h0, x1, h1, duration, tail in self.timeline.shooting_stars
        ]
        trails += [title.draw(t, camera, tone) for title in self.titles]
        return [trail for trail in trails if trail is not None]
