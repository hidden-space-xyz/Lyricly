"""How the desert evolves along the song: the sandstorm, the light, the camera and the dune that crosses the picture."""

from ... import timeline

HOLD = 5.0
ARRIVAL = 2.5
FAR, NEAR, TOUCHING, OVER, GONE = -62.0, -34.0, -8.0, 17.0, 46.0
PACE = 1.2
SHORTEST = 15.0


class Timeline(timeline.NightTimeline):
    """The weather of the desert.

    The sky stays clear until the first verse is about to start, however long the intro is, so that the title is seen.
    """

    MOODS = {
        "storm": (0.04, {"SOFT": (0.06, 0.04), "NORMAL": (0.42, 0.46), "INTENSE": (0.86, 0.94), "VERY INTENSE": (1.10, 1.18)}),
        "wind": (1.0, {"SOFT": (1.2, 1.0), "NORMAL": (7.0, 8.5), "INTENSE": (20.0, 23.0), "VERY INTENSE": (29.0, 33.0)}),
        "clouds": (0.24, {"SOFT": (0.26, 0.24), "NORMAL": (0.36, 0.38), "INTENSE": (0.46, 0.48), "VERY INTENSE": (0.54, 0.56)}),
        "light": (1.0, {"SOFT": (1.0, 1.0), "NORMAL": (0.96, 0.96), "INTENSE": (0.92, 0.92), "VERY INTENSE": (0.88, 0.88)}),
        "push": (0.0, {"SOFT": (0.30, 0.42), "NORMAL": (0.50, 0.62), "INTENSE": (0.72, 0.86), "VERY INTENSE": (0.90, 1.0)}),
        "trickle": (0.6, {"SOFT": (1.0, 1.0), "NORMAL": (0.55, 0.55), "INTENSE": (0.10, 0.10), "VERY INTENSE": (0.0, 0.0)}),
    }

    def __init__(self, verses, duration, notes=(), curves=None, events=None):
        spans = timeline.group_sections(verses)
        automatic = {"dune": self.cross(spans, duration)}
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
        return *super().curve_names(), "dune"

    @staticmethod
    def cross(spans, duration):
        """Metres from the ship to the crest of the dune, which buries it during the longest soft section.

        Without soft sections it does so during the longest of the normal ones or, in the last instance, of all. If it
        has no time to arrive from far away, it is already near when the song begins. While there is another soft
        section before, it waits, because the sand only runs when it moves.
        """
        for names in (("SOFT",), ("NORMAL",), ("INTENSE", "VERY INTENSE")):
            chosen = [span for span in spans if span[0] in names]
            if chosen:
                break
        _, start, end = max(chosen, key=lambda span: span[2] - span[1])
        end = min(max(end, start + SHORTEST), duration)
        gone = min(end + 26.0, duration)
        quiet = [span for span in spans if span[0] == "SOFT" and span[2] < start]
        waits, leaves = quiet[-1][1:] if quiet else (0.75 * start, 0.75 * start)
        near = max(NEAR, TOUCHING - PACE * (start - leaves))
        points = [
            (0.0, max(FAR, TOUCHING - PACE * start)), (waits, near), (leaves, near + 1.0), (start, TOUCHING),
            (end, OVER), (gone, min(GONE, OVER + PACE * (gone - end))),
        ]
        return [points[0], *(point for before, point in zip(points, points[1:]) if point[0] > before[0] + 0.01)]
