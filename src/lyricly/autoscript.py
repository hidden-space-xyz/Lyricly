"""Write a first script automatically: sections, rows, typefaces, entrances, exits and word effects."""

import re

from .errors import LyriclyError
from .script import SECTIONS, normalize, parse_lyrics

ROW_LENGTH = 12
MOST_ROWS = 4
KICK_WEIGHT = 0.12
STYLES = {
    "SOFT": {
        "in": ("write", "mist", "phrase", "emerge", "mist", "phrase"),
        "out": ("mist", "water", "mist", "hollow", "dust"),
        "font": ("alexbrush", "cormorant", "caslon", "allura/cormorant", "parisienne/cormorant", "caslon"),
        "highlight": (("script", "shine"), ("accent", None), ("script", "ripple"), ("script", None)),
    },
    "NORMAL": {
        "in": ("phrase", "slide", "mist", "pop"),
        "out": ("fall", "mist", "water", "ash", "threads"),
        "font": ("caslon", "lora/cormorant", "cormorant/allura", "playfair/lora", "greatvibes/cormorant"),
        "highlight": (("accent", "shine"), ("script", "wave"), ("accent", None), ("script", "grow")),
    },
    "INTENSE": {
        "in": ("slam", "gust", "charge"),
        "out": ("wind", "glass", "ash", "wind", "threads"),
        "font": ("playfair", "bodoni", "playfair/bodoni", "bodoni/playfair"),
        "highlight": (("shout", None), ("accent", "tremble"), ("shout", "shine"), ("accent", "ember")),
    },
    "VERY INTENSE": {
        "in": ("slam", "gust", "erupt", "charge"),
        "out": ("ash", "wind", "glass", "dust"),
        "font": ("playfair-black", "bodoni-black", "bodoni-black/playfair-black"),
        "highlight": (("shout", "tremble"), ("accent", "ember"), ("shout", "crack"), ("shout", None)),
    },
}
MEANINGS = {
    "en": {
        "shatter": ("break", "broke", "shatter"), "burn": ("burn", "blaze"), "ember": ("fire", "flame", "ember"), "freeze": ("cold", "freez", "frozen", "ice", "icy", "winter"),
        "heartbeat": ("heart", "pulse"), "fall": ("falling", "fell"), "shine": ("shine", "shining", "bright", "gold", "star", "light"), "wave": ("wave", "sea", "ocean"),
        "ripple": ("water", "river"), "drip": ("tear", "rain", "blood"), "tremble": ("trembl", "fear", "afraid", "shak"), "echo": ("echo", "again"), "dust": ("dust", "vanish"),
        "blackout": ("dark", "blind"), "sink": ("sink", "drown", "sank"), "recede": ("distance", "distant", "faraway"), "strike": ("never", "nothing"), "evaporate": ("smoke", "fade"),
        "hide": ("hide", "hidden"), "bars": ("prison", "cage"), "crack": ("crack", "scar"), "spin": ("spin", "turning"), "grow": ("grow",), "lift": ("rise", "rising", "fly"),
    },
    "es": {
        "shatter": ("romp", "rompi", "roto", "rota"), "burn": ("quem", "ardi", "arde"), "ember": ("fuego", "llama", "brasa"), "freeze": ("frio", "fria", "hielo", "invierno", "congel"),
        "heartbeat": ("corazon", "latid"), "fall": ("caer", "caigo", "caen"), "shine": ("brill", "luz", "estrella", "oro"), "wave": ("ola", "olas", "mar", "oceano"),
        "ripple": ("agua", "rio"), "drip": ("lagrima", "lluvia", "sangr"), "tremble": ("tiembl", "tembl", "miedo"), "echo": ("eco", "ecos"), "dust": ("polvo", "desaparec"),
        "blackout": ("oscur", "ciego", "ciega"), "sink": ("hund", "ahog"), "recede": ("lejos", "lejan", "distancia"), "strike": ("nunca", "jamas"), "evaporate": ("humo", "desvanec"),
        "hide": ("escond", "ocult"), "bars": ("prision", "jaula", "carcel"), "crack": ("grieta", "cicatri"), "spin": ("girar", "giro"), "grow": ("crec",), "lift": ("subir", "volar", "vuelo"),
    },
}
WHOLE_WORD_LENGTH = 3


def find_meaning(word, language):
    """Return the effect that illustrates ``word``, if its language has a vocabulary for it."""
    word = normalize(word)
    for effect, stems in MEANINGS.get(language, {}).items():
        if any(word == stem or (len(stem) > WHOLE_WORD_LENGTH and word.startswith(stem)) for stem in stems):
            return effect
    return None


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
    """Return the text of a complete script for the given lyrics."""
    verses = parse_lyrics(lyrics)
    if [verse["words"] for verse in verses] != [[word["text"] for word in verse["words"]] for verse in timing["verses"]]:
        raise LyriclyError("lyrics.txt has changed since it was timed; run 'lyricly analyze' again with --force")
    lines, section, stanza = [], None, None
    for k, (verse, name) in enumerate(zip(verses, classify_stanzas(verses, timing, energy, kicks))):
        if stanza is not None and verse["stanza"] != stanza:
            lines.append("")
        if name != section:
            lines.append(f"[{name}]")
        section, stanza = name, verse["stanza"]
        lines.append(_write_verse(k, verse["words"], STYLES[name], timing.get("language")))
    return "\n".join(lines) + "\n"


def _write_verse(k, words, style, language):
    tags = {}
    for j, word in enumerate(words):
        effect = find_meaning(word, language)
        if effect:
            tags = {j: f"<{'ice' if effect == 'freeze' else 'accent'},{effect}>"}
    if not tags and k % 2 == 0:
        kind, effect = style["highlight"][k // 2 % len(style["highlight"])]
        longest = max(range(len(words)), key=lambda j: (len(normalize(words[j])) > 4, j))
        tags = {longest: f"<{kind},{effect}>" if effect else f"<{kind}>"}
    breaks = split_rows(words)
    middle = min(breaks, key=lambda j: abs(sum(map(len, words[:j])) - sum(map(len, words[j:]))), default=None)
    text = ""
    for j, word in enumerate(words):
        if j:
            text += " / " if j == middle else " | " if j in breaks else " "
        text += word + tags.get(j, "")
    choice = {key: style[key][k % len(style[key])] for key in ("in", "font", "out")}
    return f"@in:{choice['in']} @font:{choice['font']} @out:{choice['out']} {text}"
