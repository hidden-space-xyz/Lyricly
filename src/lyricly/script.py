"""Readers for the two text files of a project: the plain lyrics and the annotated script."""

import re
import unicodedata

from .errors import LyriclyError
from .text.fonts import FONTS

SECTIONS = ("SOFT", "NORMAL", "INTENSE", "VERY INTENSE")
ENTRANCES = ("write", "mist", "phrase", "emerge", "pop", "slide", "slam", "charge", "gust", "erupt")
EXITS = ("mist", "wind", "fall", "dust", "ash", "glass", "threads", "water", "hollow")
KINDS = ("script", "accent", "shout", "ice")
EFFECTS = (
    "approach", "bars", "bend", "blackout", "burn", "claw", "clear", "coin", "crack", "dazzle", "double", "drip", "drop", "dust",
    "early", "echo", "ember", "engrave", "evaporate", "fall", "flicker", "flip", "focus", "freeze", "gather", "grow", "heartbeat",
    "hide", "hollow", "lift", "open", "push", "recede", "resist", "ripple", "shatter", "shine", "shrink", "sink", "smear", "spin",
    "split", "squeeze", "stain", "strike", "threads", "tremble", "unmirror", "wave",
)


def normalize(text):
    """Lowercase ``text`` and drop its accents and punctuation."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if c.isalnum())


def parse_lyrics(text):
    """Split plain lyrics into verses.

    Blank lines and ``[headings]`` start a new stanza. A heading that names one of ``SECTIONS`` sets
    the intensity from there on; any other heading, such as ``[Chorus]``, leaves it to be measured.
    """
    verses, section, stanza, pending = [], None, 0, False
    for line in text.lstrip("\ufeff").splitlines():
        line = line.strip()
        heading = re.fullmatch(r"\[(.+)\]", line)
        if heading:
            name = heading[1].strip().upper()
            section, pending = name if name in SECTIONS else None, True
        elif not line:
            pending = True
        elif any(normalize(word) for word in line.split()):
            if pending and verses:
                stanza += 1
            pending = False
            verses.append({"section": section, "stanza": stanza, "words": join_marks(line.split())})
    if not verses:
        raise LyriclyError("the lyrics are empty")
    return verses


def join_marks(tokens):
    """Attach tokens without letters, such as a lone dash, to the word before them."""
    words = []
    for token in tokens:
        if normalize(token) or not words:
            words.append(token)
        else:
            words[-1] += "\u00a0" + token
    if len(words) > 1 and not normalize(words[0]):
        words[:2] = [words[0] + "\u00a0" + words[1]]
    return words


def parse_script(text):
    """Read an annotated script into verses ready to be merged with their timing."""
    verses, section = [], "NORMAL"
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        heading = re.fullmatch(r"\[(.+)\]", line)
        if heading:
            section = _choose(number, "section", heading[1].strip().upper(), SECTIONS)
            continue
        verse = {"section": section, "entrance": "mist", "exit": "mist", "fonts": ["cormorant", "cormorant"], "invisible": False}
        while line.startswith("@"):
            directive, _, line = line.partition(" ")
            line = line.lstrip()
            name, _, value = directive[1:].partition(":")
            if name == "invisible":
                verse["invisible"] = True
            elif name == "in":
                verse["entrance"] = _choose(number, "entrance", value, ENTRANCES)
            elif name == "out":
                verse["exit"] = _choose(number, "exit", value, EXITS)
            elif name == "font":
                fonts = [_choose(number, "font", font, FONTS) for font in value.split("/")]
                verse["fonts"] = [fonts[0], fonts[-1]]
            else:
                raise LyriclyError(f"script line {number}: unknown directive '@{name}'")
        verse["words"] = _parse_words(number, line)
        verses.append(verse)
    if not verses:
        raise LyriclyError("the script is empty")
    return verses


def _parse_words(number, line):
    words, half, row, empty = [], 0, 0, True
    for token in re.findall(r"[^ ]+", line):
        if token in ("|", "/"):
            if empty:
                raise LyriclyError(f"script line {number}: there is an empty row")
            half += token == "/"
            if half > 1:
                raise LyriclyError(f"script line {number}: use ' / ' at most once")
            row, empty = row + 1, True
            continue
        match = re.fullmatch(r"([^<>]+)(?:<([^<>]+)>)?", token)
        if not match:
            raise LyriclyError(f"script line {number}: cannot read '{token}'")
        word = {"text": match[1], "half": half, "line": row, "kind": "base", "effect": None}
        for tag in (match[2] or "").split(","):
            if tag in KINDS:
                word["kind"] = tag
            elif tag:
                word["effect"] = _choose(number, "tag", tag, EFFECTS)
        words.append(word)
        empty = False
    if empty:
        raise LyriclyError(f"script line {number}: there is an empty row")
    return words


def _choose(number, what, value, options):
    if value not in options:
        raise LyriclyError(f"script line {number}: unknown {what} '{value}'; use one of {', '.join(options)}")
    return value


def merge_timing(verses, timing):
    """Add the start and the end of every word to the verses of a script."""
    timed = timing["verses"]
    if len(verses) != len(timed):
        raise LyriclyError(f"the script has {len(verses)} verses and timing.json has {len(timed)}")
    for number, (verse, source) in enumerate(zip(verses, timed), 1):
        if len(verse["words"]) != len(source["words"]):
            raise LyriclyError(f"verse {number}: the script has {len(verse['words'])} words and timing.json has {len(source['words'])}")
        for word, spoken in zip(verse["words"], source["words"]):
            if word["text"] != spoken["text"]:
                raise LyriclyError(f"verse {number}: '{word['text']}' in the script is '{spoken['text']}' in timing.json")
            word["start"], word["end"] = spoken["start"], spoken["end"]
        verse["start"], verse["end"] = verse["words"][0]["start"], verse["words"][-1]["end"]
    return verses


def load_verses(project):
    """Read the script of a project together with its word timing."""
    text = project.require(project.script, "script").read_text(encoding="utf-8")
    return merge_timing(parse_script(text), project.read_timing())
