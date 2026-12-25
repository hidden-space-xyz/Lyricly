"""Readers for the two text files of a project: the lyrics, with the tags of their words, and the script."""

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
    """Split the lyrics into verses and read the tags of their words.

    Blank lines and ``[headings]`` start a new stanza. A heading that names one of ``SECTIONS`` sets
    the intensity from there on; any other heading, such as ``[Chorus]``, leaves it to be measured.
    """
    verses, section, stanza, pending = [], None, 0, False
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = line.strip()
        heading = re.fullmatch(r"\[(.+)\]", line)
        if heading:
            name = heading[1].strip().upper()
            section, pending = name if name in SECTIONS else None, True
        elif not line:
            pending = True
        else:
            words = join_marks([_parse_word(number, token) for token in line.split()])
            if any(normalize(word["text"]) for word in words):
                if pending and verses:
                    stanza += 1
                pending = False
                verses.append({"section": section, "stanza": stanza, "words": words})
    if not verses:
        raise LyriclyError("the lyrics are empty")
    return verses


def _parse_word(number, token):
    match = re.fullmatch(r"([^<>]+)(?:<([^<>]+)>)?", token)
    if not match:
        raise LyriclyError(f"lyrics line {number}: cannot read '{token}'; write the tags after the word and its punctuation, without spaces")
    word = {"text": match[1], "kind": "base", "effect": None}
    for tag in filter(None, (match[2] or "").split(",")):
        _choose(f"lyrics line {number}", "tag", tag, KINDS + EFFECTS)
        word["kind" if tag in KINDS else "effect"] = tag
    return word


def join_marks(tokens):
    """Attach tokens without letters, such as a lone dash, to the word before them."""
    words = []
    for token in tokens:
        if normalize(token["text"]) or not words:
            words.append(token)
        else:
            words[-1]["text"] += "\u00a0" + token["text"]
    if len(words) > 1 and not normalize(words[0]["text"]):
        mark = words.pop(0)
        words[0]["text"] = mark["text"] + "\u00a0" + words[0]["text"]
    return words


def parse_script(text):
    """Read a script into verses ready to be merged with their tags and their timing."""
    verses, section = [], "NORMAL"
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line, where = line.strip(), f"script line {number}"
        if not line:
            continue
        heading = re.fullmatch(r"\[(.+)\]", line)
        if heading:
            section = _choose(where, "section", heading[1].strip().upper(), SECTIONS)
            continue
        verse = {"section": section, "entrance": "mist", "exit": "mist", "fonts": ["cormorant", "cormorant"], "invisible": False}
        while line.startswith("@"):
            directive, _, line = line.partition(" ")
            line = line.lstrip()
            name, _, value = directive[1:].partition(":")
            if name == "invisible":
                verse["invisible"] = True
            elif name == "in":
                verse["entrance"] = _choose(where, "entrance", value, ENTRANCES)
            elif name == "out":
                verse["exit"] = _choose(where, "exit", value, EXITS)
            elif name == "font":
                fonts = [_choose(where, "font", font, FONTS) for font in value.split("/")]
                verse["fonts"] = [fonts[0], fonts[-1]]
            else:
                raise LyriclyError(f"{where}: unknown directive '@{name}'")
        verse["words"] = _parse_words(where, line)
        verses.append(verse)
    if not verses:
        raise LyriclyError("the script is empty")
    return verses


def _parse_words(where, line):
    words, half, row, empty = [], 0, 0, True
    for token in re.findall(r"[^ ]+", line):
        if token in ("|", "/"):
            if empty:
                raise LyriclyError(f"{where}: there is an empty row")
            half += token == "/"
            if half > 1:
                raise LyriclyError(f"{where}: use ' / ' at most once")
            row, empty = row + 1, True
            continue
        if "<" in token or ">" in token:
            raise LyriclyError(f"{where}: cannot read '{token}'; the tags of the words go in lyrics.txt")
        words.append({"text": token, "half": half, "line": row})
        empty = False
    if empty:
        raise LyriclyError(f"{where}: there is an empty row")
    return words


def _choose(where, what, value, options):
    if value not in options:
        raise LyriclyError(f"{where}: unknown {what} '{value}'; use one of {', '.join(options)}")
    return value


def merge_sources(verses, lyrics, timed):
    """Add to every word of a script its tags, from the lyrics, and its start and end, from the timing."""
    for name, source in (("lyrics.txt", lyrics), ("timing.json", timed)):
        if len(verses) != len(source):
            raise LyriclyError(f"the script has {len(verses)} verses and {name} has {len(source)}")
        for number, (verse, other) in enumerate(zip(verses, source), 1):
            if len(verse["words"]) != len(other["words"]):
                raise LyriclyError(f"verse {number}: the script has {len(verse['words'])} words and {name} has {len(other['words'])}")
            for word, match in zip(verse["words"], other["words"]):
                if word["text"] != match["text"]:
                    raise LyriclyError(f"verse {number}: '{word['text']}' in the script is '{match['text']}' in {name}")
                word.update(match)
    for verse in verses:
        verse["start"], verse["end"] = verse["words"][0]["start"], verse["words"][-1]["end"]
    return verses


def load_verses(project):
    """Read the script of a project together with the tags of its lyrics and its word timing."""
    script = parse_script(project.require(project.script, "script").read_text(encoding="utf-8"))
    lyrics = parse_lyrics(project.require(project.lyrics, "new").read_text(encoding="utf-8"))
    return merge_sources(script, lyrics, project.read_timing()["verses"])
