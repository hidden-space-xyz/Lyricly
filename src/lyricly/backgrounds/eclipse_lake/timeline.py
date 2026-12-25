"""How the lake evolves along the song: weather, light, camera tilt and one-off events."""

import math

from ... import timeline

TILT_SPEED = math.radians(62) / 18
MAX_TILT = 1.3
RAMP = 8.0
STAR_PATHS = (
    (-1180, 610, 1180, 250, 2.3, 520),
    (1180, 600, -1180, 380, 2.5, 460),
    (-1180, 560, 1180, 655, 2.6, 420),
    (1180, 620, -1180, 370, 2.5, 480),
    (-1180, 560, 1180, 130, 2.4, 520),
)
BOLT_PATHS = ((1560, 1700), (330, 190), (1740, 1600), (250, 390))
FIRST_STAR = 3.4
TITLE_TIME = 9.6
MIN_TITLE_TIME = 6.0


class Timeline(timeline.Timeline):
    """The weather of the lake, what happens in it and the movement of the camera."""

    MOODS = {
        "swell": (0.05, {"SOFT": (0.07, 0.13), "NORMAL": (0.30, 0.36), "INTENSE": (0.92, 1.0), "VERY INTENSE": (1.20, 1.30)}),
        "fire": (0.0, {"SOFT": (0.0, 0.0), "NORMAL": (0.12, 0.18), "INTENSE": (0.92, 1.0), "VERY INTENSE": (1.20, 1.28)}),
        "heat": (0.0, {"SOFT": (0.0, 0.0), "NORMAL": (0.37, 0.39), "INTENSE": (0.74, 0.80), "VERY INTENSE": (1.0, 1.0)}),
        "silt": (0.0, {"SOFT": (0.0, 0.0), "NORMAL": (0.30, 0.38), "INTENSE": (0.55, 0.65), "VERY INTENSE": (0.92, 1.0)}),
        "clouds": (0.30, {"SOFT": (0.34, 0.38), "NORMAL": (0.41, 0.43), "INTENSE": (0.50, 0.51), "VERY INTENSE": (0.54, 0.55)}),
        "wind": (0.6, {"SOFT": (0.6, 0.8), "NORMAL": (1.1, 1.2), "INTENSE": (2.6, 2.8), "VERY INTENSE": (3.5, 3.7)}),
        "light": (0.94, {"SOFT": (1.0, 1.0), "NORMAL": (1.0, 1.0), "INTENSE": (1.12, 1.13), "VERY INTENSE": (1.22, 1.22)}),
        "zoom": (1.0, {"SOFT": (1.0, 1.012), "NORMAL": (1.012, 1.02), "INTENSE": (1.028, 1.034), "VERY INTENSE": (1.05, 1.06)}),
    }
    EVENTS = {"title": 2, "drops": 1, "shooting_stars": 7, "lightning": 3, "light_pulses": 1, "light_beams": 2}

    def place_events(self, verses, notes):
        self.arrive = max(0.0, verses[0]["start"] - 0.41)
        self.depart = verses[-1]["end"] + 2.55
        self.drops = [float(t) for t in notes if t < self.arrive or t > self.depart - 1.0]
        self.title = self._place_title()
        self.shooting_stars = self._place_stars()
        self.lightning = self._place_lightning()
        self.light_pulses = []
        self.light_beams = []

    def _place_title(self):
        start = min(max(self.arrive - 7.8, 0.9), FIRST_STAR)
        end = min(start + TITLE_TIME, self.arrive + 0.3)
        return [(start, end)] if end - start >= MIN_TITLE_TIME else []

    def _place_stars(self):
        times = []
        for start, end in ((self.title[0][0] if self.title else FIRST_STAR, self.arrive), (self.depart + 6.9, self.duration - 5.0)):
            while start + 3.0 < end:
                times.append(start)
                start += 9.7
        times += [a + 0.37 * (b - a) for name, a, b in self.spans if name in ("SOFT", "NORMAL") and b - a > 25]
        return [(t, *STAR_PATHS[k % len(STAR_PATHS)]) for k, t in enumerate(sorted(times))]

    def _place_lightning(self):
        times = []
        for name, start, end in self.spans:
            t = start + 1.2
            while name == "VERY INTENSE" and t < end - 1.5:
                times.append(t)
                t += 4.2
        return [(t, *BOLT_PATHS[k % len(BOLT_PATHS)]) for k, t in enumerate(times)]

    def title_star(self, start):
        """The shooting star that writes a title: the one that passes within a second of ``start``, or a new one."""
        star = min(self.shooting_stars, key=lambda star: abs(star[0] - start), default=None)
        if star is None or abs(star[0] - start) > 1:
            star = (start, *STAR_PATHS[0])
            self.shooting_stars.append(star)
        return star

    def tilt_at(self, t):
        """Angle of the camera above the lake: it comes down for the first verse and rises after the last."""
        coming_down = t < self.arrive
        elapsed = self.arrive - t if coming_down else max(t - self.depart, 0.0)
        available = self.arrive if coming_down else self.duration - self.depart
        speed = min(TILT_SPEED, MAX_TILT / max(available - RAMP / 2, 0.1))
        u = min(elapsed / RAMP, 1.0)
        return speed * (RAMP * (u**3 - u**4 / 2) + max(elapsed - RAMP, 0.0))
