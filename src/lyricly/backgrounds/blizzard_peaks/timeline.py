"""How the mountains evolve along the song: the snow, the wind and the light."""

from ... import timeline


class Timeline(timeline.NightTimeline):
    """The weather of the mountains."""

    MOODS = {
        "storm": (0.05, {"SOFT": (0.08, 0.14), "NORMAL": (0.44, 0.50), "INTENSE": (0.80, 0.86), "VERY INTENSE": (1.0, 1.0)}),
        "wind": (1.2, {"SOFT": (1.4, 2.0), "NORMAL": (8.0, 9.5), "INTENSE": (22.0, 25.0), "VERY INTENSE": (34.0, 38.0)}),
        "heat": (0.0, {"SOFT": (0.0, 0.0), "NORMAL": (0.37, 0.39), "INTENSE": (0.74, 0.80), "VERY INTENSE": (1.0, 1.0)}),
        "clouds": (0.28, {"SOFT": (0.30, 0.34), "NORMAL": (0.42, 0.44), "INTENSE": (0.52, 0.54), "VERY INTENSE": (0.58, 0.60)}),
        "light": (0.92, {"SOFT": (1.0, 1.0), "NORMAL": (1.0, 1.0), "INTENSE": (1.12, 1.14), "VERY INTENSE": (1.24, 1.24)}),
    }
