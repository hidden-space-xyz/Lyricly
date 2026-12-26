"""How the mountains evolve along the song: the snow, the wind, the light, the camera and the lightning."""

from ... import timeline

BOLT_PATHS = ((330, 236), (1610, 1702), (640, 520), (1290, 1420), (60, 150), (1840, 1760))


class Timeline(timeline.NightTimeline):
    """The weather of the mountains."""

    MOODS = {
        "storm": (0.05, {"SOFT": (0.08, 0.14), "NORMAL": (0.50, 0.56), "INTENSE": (0.86, 0.92), "VERY INTENSE": (1.12, 1.18)}),
        "wind": (1.2, {"SOFT": (1.4, 2.0), "NORMAL": (10.0, 12.0), "INTENSE": (27.0, 30.0), "VERY INTENSE": (42.0, 47.0)}),
        "clouds": (0.28, {"SOFT": (0.30, 0.34), "NORMAL": (0.46, 0.48), "INTENSE": (0.56, 0.58), "VERY INTENSE": (0.62, 0.64)}),
        "light": (0.92, {"SOFT": (1.0, 1.0), "NORMAL": (0.92, 0.92), "INTENSE": (0.90, 0.90), "VERY INTENSE": (0.86, 0.86)}),
        "push": (0.0, {"SOFT": (0.0, 0.12), "NORMAL": (0.24, 0.42), "INTENSE": (0.60, 0.80), "VERY INTENSE": (0.88, 1.0)}),
    }
    EVENTS = timeline.NightTimeline.EVENTS | {"lightning": 3}
    LEADS = {"VERY INTENSE": 2.5}

    def place_events(self, verses, notes):
        super().place_events(verses, notes)
        times = []
        for name, start, end in self.spans:
            t, pause = {"INTENSE": (start + 3.0, 5.3), "VERY INTENSE": (start + 0.8, 2.9)}.get(name, (end, 1.0))
            while t < end - 1.0:
                times.append(t)
                t += pause
        self.lightning = [(t, *BOLT_PATHS[k % len(BOLT_PATHS)]) for k, t in enumerate(times)]
