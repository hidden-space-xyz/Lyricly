"""How a song evolves: the sections of its verses, and the curves and one-off events derived from them."""


def group_sections(verses):
    """Merge consecutive verses of the same section into ``(name, start, end)`` spans."""
    spans = []
    for verse in verses:
        if spans and spans[-1][0] == verse["section"]:
            spans[-1][2] = verse["end"]
        else:
            spans.append([verse["section"], verse["start"], verse["end"]])
    return [tuple(span) for span in spans]


def build_curve(rest, levels, spans, duration):
    """Ease from section to section, starting the change shortly before each one arrives."""
    points = [(0.0, rest)]
    for name, start, end in spans:
        length = end - start
        for t, value in zip((start + min(7.0, 0.35 * length), end - min(13.0, 0.40 * length)), levels[name]):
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
    its name, and ``EVENTS`` says how many numbers describe each one.
    """

    MOODS = {}
    EVENTS = {}

    def __init__(self, verses, duration, notes=(), curves=None, events=None):
        self.duration = duration
        self.spans = group_sections(verses)
        fade_in, fade_out = min(2.6, 0.2 * duration), min(5.55, 0.3 * duration)
        self.curves = {name: build_curve(rest, levels, self.spans, duration) for name, (rest, levels) in self.MOODS.items()}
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
