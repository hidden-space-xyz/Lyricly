"""How the lake evolves along the song: weather, light and one-off events."""

from ... import timeline

BOLT_PATHS = ((1560, 1700), (330, 190), (1740, 1600), (250, 390))


class Timeline(timeline.NightTimeline):
    """The weather of the lake and what happens in it."""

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
    EVENTS = timeline.NightTimeline.EVENTS | {"drops": 1, "lightning": 3, "light_pulses": 1, "light_beams": 2}

    def place_events(self, verses, notes):
        super().place_events(verses, notes)
        self.drops = [float(t) for t in notes if t < self.arrive or t > self.depart - 1.0]
        self.lightning = self._place_lightning()
        self.light_pulses = []
        self.light_beams = []

    def _place_lightning(self):
        times = []
        for name, start, end in self.spans:
            t = start + 1.2
            while name == "VERY INTENSE" and t < end - 1.5:
                times.append(t)
                t += 4.2
        return [(t, *BOLT_PATHS[k % len(BOLT_PATHS)]) for k, t in enumerate(times)]
