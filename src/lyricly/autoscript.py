"""Write a first script automatically: sections, rows, typefaces, entrances and exits."""

import re
from collections import Counter

from .errors import LyriclyError
from .script import SECTIONS, normalize, parse_lyrics

ROW_LENGTH = 12
MOST_ROWS = 4
KICK_WEIGHT = 0.12
STYLES = {
    "SOFT": {
        "in": ("write", "mist", "drift", "hollow", "phrase", "water", "write/mist", "dust", "emerge", "threads"),
        "out": ("mist", "dust", "write", "water", "drift", "hollow", "ink", "threads", "mist/drift"),
        "font": ("alexbrush", "cormorant", "caslon", "allura/cormorant", "parisienne/cormorant", "caslon"),
    },
    "NORMAL": {
        "in": ("rise", "phrase", "slide", "turn", "mist", "pop", "roll", "water", "slide/rise"),
        "out": ("sink", "fall", "slide", "threads", "roll", "mist", "turn", "ash"),
        "font": ("caslon", "lora/cormorant", "cormorant/allura", "playfair/lora", "greatvibes/cormorant"),
    },
    "INTENSE": {
        "in": ("slam", "whip", "flash", "gust", "glass", "charge", "flash/slam"),
        "out": ("burst", "wind", "glass", "whip", "ash", "burst/whip", "erupt", "implode"),
        "font": ("playfair", "bodoni", "playfair/bodoni", "bodoni/playfair"),
    },
    "VERY INTENSE": {
        "in": ("flash", "quake", "slam", "erupt", "ash", "whip", "charge"),
        "out": ("burst", "glass", "erupt/burst", "implode", "burst", "ash"),
        "font": ("playfair-black", "bodoni-black", "bodoni-black/playfair-black"),
    },
}


def split_rows(words):
    """Return the indices at which a verse breaks into rows of similar length, preferring punctuation.

    Short words, usually articles and prepositions, are kept away from the end of a row.
    """
    lengths = [len(word) + 1 for word in words]
    count = max(1, min(MOST_ROWS, len(words), round(sum(lengths) / ROW_LENGTH)))
    target = sum(lengths) / count
    best = {(0, 0): (0.0, [])}
    for rows in range(1, count + 1):
        for end in range(rows, len(words) + 1):
            options = []
            for start in range(rows - 1, end):
                if (rows - 1, start) in best:
                    cost, breaks = best[(rows - 1, start)]
                    cost += (sum(lengths[start:end]) - target) ** 2
                    if end < len(words):
                        if re.search(r"[,.;:!?\u2026\u2014-]$", words[end - 1]):
                            cost -= 20
                        elif len(normalize(words[end - 1])) <= 3:
                            cost += 25
                    options.append((cost, breaks + [end]))
            best[(rows, end)] = min(options)
    return best[(count, len(words))][1][:-1]


def classify_stanzas(verses, timing, energy, kicks, fps=60):
    """Name the section of each stanza, measuring it when the lyrics do not say it.

    The measure adds the loudness of the mix to the number of kicks per second, because many
    productions keep the same loudness and change only the drums.
    """
    spans = {}
    for verse, timed in zip(verses, timing["verses"]):
        start, end = timed["words"][0]["start"], timed["words"][-1]["end"]
        spans[verse["stanza"]] = (spans.get(verse["stanza"], (start,))[0], end)
    levels = {}
    for stanza, (start, end) in spans.items():
        loudness = energy[int(start * fps) : max(int(end * fps), int(start * fps) + 1)]
        count = sum(start <= t < end for t in kicks)
        levels[stanza] = float(sum(loudness)) / max(len(loudness), 1) + KICK_WEIGHT * count / max(end - start, 0.1)
    low, high = min(levels.values()), max(levels.values())
    names = []
    for verse in verses:
        if verse["section"]:
            names.append(verse["section"])
        elif high - low < 0.08:
            names.append("NORMAL")
        else:
            position = (levels[verse["stanza"]] - low) / max(high - low, 0.30)
            names.append(SECTIONS[sum(position >= limit for limit in (0.35, 0.55, 0.95))])
    return names


def write_script(lyrics, timing, energy, kicks):
    """Return the text of a complete script for the given lyrics.

    Each section goes through its own entrances and exits, in lists of different lengths so that the pairs change.
    """
    verses = parse_lyrics(lyrics)
    words = [[word["text"] for word in verse["words"]] for verse in verses]
    if words != [[word["text"] for word in verse["words"]] for verse in timing["verses"]]:
        raise LyriclyError("lyrics.txt has changed since it was timed; run 'lyricly analyze' again with --force")
    lines, section, stanza, uses = [], None, None, Counter()
    for k, (verse, name) in enumerate(zip(verses, classify_stanzas(verses, timing, energy, kicks))):
        if stanza is not None and verse["stanza"] != stanza:
            lines.append("")
        if name != section:
            lines.append(f"[{name}]")
        section, stanza = name, verse["stanza"]
        style = STYLES[name]
        fonts, entrances, exits = style["font"], style["in"], style["out"]
        choice = f"@in:{entrances[uses[name] % len(entrances)]} @font:{fonts[k % len(fonts)]} @out:{exits[uses[name] % len(exits)]}"
        lines.append(f"{choice} {_write_rows(words[k])}")
        uses[name] += 1
    return "\n".join(lines) + "\n"


def _write_rows(words):
    breaks = split_rows(words)
    middle = min(breaks, key=lambda j: abs(sum(map(len, words[:j])) - sum(map(len, words[j:]))), default=None)
    text = ""
    for j, word in enumerate(words):
        if j:
            text += " / " if j == middle else " | " if j in breaks else " "
        text += word
    return text
