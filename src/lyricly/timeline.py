"""How a song evolves: the sections of its verses, and the curves and one-off events derived from them."""

import math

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
FIRST_STAR = 3.4
TITLE_TIME = 9.6
MIN_TITLE_TIME = 6.0


def group_sections(verses):
    """Merge consecutive verses of the same section into ``(name, start, end)`` spans."""
    spans = []
    for verse in verses:
        if spans and spans[-1][0] == verse["section"]:
            spans[-1][2] = verse["end"]
        else:
            spans.append([verse["section"], verse["start"], verse["end"]])
    return [tuple(span) for span in spans]


def build_curve(rest, levels, spans, duration, leads):
    """Ease from section to section, starting the change shortly before each one arrives.

    ``leads`` says how many seconds before its end a section starts to change, when it is not the usual time.
    """
    points = [(0.0, rest)]
    for name, start, end in spans:
        length = end - start
        for t, value in zip((start + min(7.0, 0.35 * length), end - min(leads.get(name, 13.0), 0.40 * length)), levels[name]):
            if t > points[-1][0] + 0.01:
                points.append((t, value))
    for t in (spans[-1][2] + 4.0, duration):
        if t > points[-1][0] + 0.01:
            points.append((t, rest))
    return points


class Timeline:
    """Curves and events of a song.

    Everything is derived from the sections, the word timing and the notes of the music; the
    ``[curves]`` and ``[events]`` tables of ``song.toml`` replace the parts that they define.

    Each background extends it with its own ``MOODS`` and ``EVENTS``. A mood is a curve with its value at rest and
    the two values that it goes through in each section. An event is a list of moments, stored in an attribute with
    its name, and ``EVENTS`` says how many numbers describe each one. ``LEADS`` is that of ``build_curve``.
    """

    MOODS = {}
    EVENTS = {}
    LEADS = {}

    def __init__(self, verses, duration, notes=(), curves=None, events=None):
        self.duration = duration
        self.spans = group_sections(verses)
        fade_in, fade_out = min(2.6, 0.2 * duration), min(5.55, 0.3 * duration)
        self.curves = {name: build_curve(rest, levels, self.spans, duration, self.LEADS) for name, (rest, levels) in self.MOODS.items()}
        self.curves["fade"] = [(0.0, 0.0), (fade_in, 1.0), (duration - fade_out, 1.0), (duration - 0.28 * fade_out, 0.0), (duration, 0.0)]
        self.curves.update({name: [tuple(point) for point in points] for name, points in (curves or {}).items()})
        self.place_events(verses, notes)
        for name, rows in (events or {}).items():
            setattr(self, name, [tuple(row) if isinstance(row, list) else row for row in rows])

    @classmethod
    def curve_names(cls):
        """Names of the curves that ``song.toml`` can replace."""
        return *cls.MOODS, "fade"

    def place_events(self, verses, notes):
        """Give every event of ``EVENTS`` its automatic moments."""


class NightTimeline(Timeline):
    """A song that begins and ends looking at the stars: its title, its shooting stars and the tilt of the camera."""

    EVENTS = {"title": 2, "shooting_stars": 7}

    def place_events(self, verses, notes):
        self.arrive = max(0.0, verses[0]["start"] - 0.41)
        self.depart = verses[-1]["end"] + 2.55
        self.title = self._place_title()
        self.shooting_stars = self._place_stars()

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

    def title_star(self, start):
        """The shooting star that writes a title: the one that passes within a second of ``start``, or a new one."""
        star = min(self.shooting_stars, key=lambda star: abs(star[0] - start), default=None)
        if star is None or abs(star[0] - start) > 1:
            star = (start, *STAR_PATHS[0])
            self.shooting_stars.append(star)
        return star

    def tilt_at(self, t):
        """Angle of the camera above the horizon: it comes down for the first verse and rises after the last."""
        coming_down = t < self.arrive
        elapsed = self.arrive - t if coming_down else max(t - self.depart, 0.0)
        available = self.arrive if coming_down else self.duration - self.depart
        speed = min(TILT_SPEED, MAX_TILT / max(available - RAMP / 2, 0.1))
        u = min(elapsed / RAMP, 1.0)
        return speed * (RAMP * (u**3 - u**4 / 2) + max(elapsed - RAMP, 0.0))
