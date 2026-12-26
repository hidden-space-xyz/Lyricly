"""What every background shares: the song, the words and the lens."""

import numpy as np
import torch.nn.functional as F

from ..easing import keyframes, smoothstep
from ..geometry import frame, H, TICKS
from .core import noise
from .lens import Lens
from .lyrics import Lyrics
from .rhythm import Rhythm


class Scene:
    """Everything on screen, drawn one frame at a time.

    Each background extends it with ``draw``, which returns the picture of an instant in linear light. ``HORIZON`` is
    the height of the frame at which the distance vanishes, and ``WORDS_END`` the one that the words never pass, which
    is the floor of their area when it is not set.
    """

    HORIZON = H
    WORDS_END = None

    def __init__(self, project, verses, timeline):
        self.timeline, self.curves = timeline, timeline.curves
        self.ticks = int(timeline.duration * TICKS) + 40
        self.n1, self.n2, self.n3 = noise(3), noise(11), noise(29, exponent=1.42)
        self.lyrics = Lyrics(project, verses, self.n3, self.n1, self.WORDS_END or project.background.AREA.floor)
        with np.load(project.require(project.features, "analyze")) as features:
            self.rhythm = Rhythm(features, self.ticks)
        self.lens = Lens(self.n3, self.HORIZON)
        self.blackouts = [(p["start"], v["end"]) for v in verses for p in v["words"] if p["effect"] == "blackout"]

    def draw(self, t):
        """Return the picture at ``t`` seconds, before it is developed."""
        raise NotImplementedError

    def reset(self):
        """Forget what was kept from the last frames, before jumping to another part of the song."""

    def level(self, curve, t):
        """Value of a curve of the timeline at ``t`` seconds."""
        return keyframes(self.curves[curve], t)

    def tick(self, t):
        """Position of an instant in the curves with ``TICKS`` samples per second."""
        return min(int(round(t * TICKS)), int(self.timeline.duration * TICKS))

    def black_out(self, img, t, ink):
        """Darken everything except the words, whose opacity is ``ink``, while a ``blackout`` lasts."""
        for start, stop in self.blackouts:
            blindness = smoothstep(-0.25, 0.30, t - start) * (1 - smoothstep(stop, stop + 2.5, t))
            if ink is not None and blindness:
                img = img * (1 - 0.90 * blindness * (1 - F.pad(ink, (0, 0, 0, frame.height - len(ink)))))
        return img

    def frame(self, t, deep=False):
        """Render the frame at ``t`` seconds as an 8-bit RGB tensor or, when it is ``deep``, as 10-bit P010 video."""
        return self.lens.develop(self.draw(t), self.level("fade", t) * 1.02, deep)
