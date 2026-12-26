"""How the desert evolves along the song: the sandstorm, the light, the camera and the damage of the ship."""

from ... import timeline

HOLD = 5.0
ARRIVAL = 2.5
PACES = {"SOFT": 0.8, "NORMAL": 1.0, "INTENSE": 2.6, "VERY INTENSE": 3.6}


class Timeline(timeline.NightTimeline):
    """The weather of the desert.

    The sky stays clear until the first verse is about to start, however long the intro is, so that the title is seen.
    """

    MOODS = {
        "storm": (0.04, {"SOFT": (0.07, 0.06), "NORMAL": (0.42, 0.46), "INTENSE": (1.00, 1.08), "VERY INTENSE": (1.20, 1.30)}),
        "wind": (4.0, {"SOFT": (5.0, 4.5), "NORMAL": (8.0, 9.5), "INTENSE": (24.0, 27.0), "VERY INTENSE": (31.0, 35.0)}),
        "clouds": (0.24, {"SOFT": (0.26, 0.24), "NORMAL": (0.36, 0.38), "INTENSE": (0.46, 0.48), "VERY INTENSE": (0.54, 0.56)}),
        "light": (1.0, {"SOFT": (1.0, 1.0), "NORMAL": (0.96, 0.96), "INTENSE": (0.92, 0.92), "VERY INTENSE": (0.88, 0.88)}),
        "push": (0.0, {"SOFT": (0.30, 0.42), "NORMAL": (0.50, 0.62), "INTENSE": (0.72, 0.86), "VERY INTENSE": (0.90, 1.0)}),
        "trickle": (0.3, {"SOFT": (1.0, 1.0), "NORMAL": (0.55, 0.55), "INTENSE": (0.10, 0.10), "VERY INTENSE": (0.0, 0.0)}),
    }

    def __init__(self, verses, duration, notes=(), curves=None, events=None):
        spans = timeline.group_sections(verses)
        automatic = {"damage": self.wear(spans, duration)}
        for name, (rest, levels) in self.MOODS.items():
            points = timeline.build_curve(rest, levels, spans, duration, self.LEADS)
            start = spans[0][1]
            if start > 2 * HOLD:
                points[1] = (start + ARRIVAL, points[1][1])
                points.insert(1, (start - HOLD, rest))
            automatic[name] = points
        super().__init__(verses, duration, notes, automatic | (curves or {}), events)

    @classmethod
    def curve_names(cls):
        return *super().curve_names(), "damage"

    @staticmethod
    def wear(spans, duration):
        """How much of what the ship will lose has been lost: nothing until the first verse, everything after the last.

        It breaks all along the song, much faster in the intense sections.
        """
        points, total = [(0.0, 0.0), (spans[0][1] + 1.0, 0.0)], 0.0
        for name, start, end in spans:
            total += PACES[name] * (end - start)
            if end > points[-1][0] + 0.01:
                points.append((end, total))
        return [(t, value / total) for t, value in points if t <= duration]
