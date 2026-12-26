"""How the intensity of the song sets the pace at which the words enter and leave."""

from .exits import EXITS

PACE = {"SOFT": 1.7, "NORMAL": 1.0, "INTENSE": 0.8, "VERY INTENSE": 0.65}
CASCADE = {"SOFT": 0.30, "NORMAL": 0.12, "INTENSE": 0.0, "VERY INTENSE": 0.0}
FINALE = 1.5
QUICK = 0.30
DWELL = 0.35
SEEN = 0.95


def arrivals(verse):
    """Return the top and the bottom of each row of a verse, and the moment at which its place must be free."""
    rows = []
    for line in verse["rows"]:
        words = [p for p in verse["words"] if p["line"] == line]
        start = min(verse["start"] if p["effect"] == "early" else p["start"] for p in words)
        top, bottom = min(p["y"] - 1.25 * p["x_height"] for p in words), max(p["y"] + 0.45 * p["x_height"] for p in words)
        rows.append((top, bottom, start - 0.05 - 0.13 * PACE[verse["section"]]))
    return rows


def leave_together(verse, following):
    """Give every word its ``exit_start`` and its ``exit_duration`` when the verse leaves as a whole.

    With a sudden exit, all of it goes just before the ``following`` verse arrives. With any other, the rows that are
    in its way go a little before the rest. The words with an effect stay until it has been seen, if their place is
    free, and those left alone by a sudden exit fade away.
    """
    rows = arrivals(following) if following else []
    for line in verse["rows"]:
        words = [p for p in verse["words"] if p["line"] == line]
        top, bottom = min(p["y"] - 1.25 * p["x_height"] for p in words), max(p["y"] + 0.45 * p["x_height"] for p in words)
        deadline = min((free for a, b, free in rows if top < b and bottom > a), default=float("inf"))
        sung = max(p["end"] for p in words)
        for p in words:
            leave = EXITS[p["exit"]]
            duration = leave.duration * PACE[verse["section"]] if following else FINALE
            start = verse["leave"] if leave.sudden else min(verse["leave"], max(deadline - duration, min(sung, deadline - QUICK)))
            stay = min(verse["leave"] + p["linger"], p["end"] + SEEN, deadline - QUICK) if p["effect"] else start
            if leave.sudden and stay > start + 0.1:
                p["exit"] = "mist"
            p["exit_start"] = max(start, stay)
            p["exit_duration"] = min(duration, max(deadline - p["exit_start"], duration if leave.sudden else QUICK))


def schedule_exits(verse, following):
    """Give every word its ``exit_start`` and its ``exit_duration``.

    The rows leave from top to bottom and, in the calm sections, their words leave one after another. A word that is
    in the way of the ``following`` verse goes before it arrives, as slowly as the time since it was sung allows. The
    words with an effect stay as long as possible, so that it can be seen, and can linger after the verse.
    """
    pace, cascade = PACE[verse["section"]], CASCADE[verse["section"]]
    rows = arrivals(following) if following else []
    for line in verse["rows"]:
        words = [p for p in verse["words"] if p["line"] == line]
        for k, p in enumerate(words):
            duration = EXITS[p["exit"]].duration * pace if following else FINALE
            quick = min(duration, QUICK)
            early = 0.0 if p["effect"] else cascade * (1 - k / max(len(words) - 1, 1))
            top, bottom = p["y"] - 1.25 * p["x_height"], p["y"] + 0.45 * p["x_height"]
            deadline = min((free for a, b, free in rows if top < b and bottom > a), default=float("inf"))
            start = min(verse["leave"] + (p["linger"] or -0.27 * pace * (1 - line)), deadline - (quick if p["effect"] else duration)) - early
            p["exit_start"] = max(start, min(p["end"] + DWELL, max(deadline - quick, p["end"]), verse["leave"]))
            p["exit_duration"] = min(duration, max(deadline - p["exit_start"], quick))
