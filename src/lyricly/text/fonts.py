"""The typefaces a script can use."""

import struct
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

FONT_DIR = files("lyricly") / "assets" / "fonts"


@dataclass(frozen=True)
class Font:
    """A font file with the axes of its variable instance and its optical corrections.

    ``size`` evens out the apparent size between typefaces and ``ink`` is the outline, in pixels at
    an x-height of 46, that thickens the faces that are too thin over a moving background.
    """

    file: str
    size: float = 1.0
    ink: float = 0.0
    axes: tuple = ()

    @property
    def path(self):
        return str(FONT_DIR / self.file)


FONTS = {
    "alexbrush": Font("AlexBrush-Regular.ttf", 1.0, 1.4),
    "allura": Font("Allura-Regular.ttf", 0.98, 1.6),
    "parisienne": Font("Parisienne-Regular.ttf", 0.98, 1.6),
    "greatvibes": Font("GreatVibes-Regular.ttf", 1.02, 1.2),
    "petitformal": Font("PetitFormalScript-Regular.ttf", 0.92, 1.4),
    "cormorant": Font("CormorantGaramond-Italic.ttf", 1.06, 0.8, (600,)),
    "caslon": Font("LibreCaslonText-Italic.ttf", 0.98, 0.0, (400,)),
    "lora": Font("Lora-Italic.ttf", 0.96, 0.0, (500,)),
    "playfair": Font("PlayfairDisplay-Italic.ttf", 1.0, 0.0, (600,)),
    "playfair-black": Font("PlayfairDisplay-Italic.ttf", 1.0, 0.0, (900,)),
    "bodoni": Font("BodoniModa-Italic.ttf", 0.98, 0.6, (600, 11)),
    "bodoni-black": Font("BodoniModa-Italic.ttf", 0.98, 0.6, (800, 11)),
    "cinzel": Font("Cinzel.ttf", 0.92, 1.2, (400,)),
    "cinzel-black": Font("Cinzel.ttf", 1.0, 0.0, (900,)),
}
FLOURISHES = ("greatvibes", "allura", "alexbrush", "parisienne")
SHOUT = "cinzel-black"


@lru_cache(maxsize=None)
def x_height_ratio(path):
    """Read the x-height of a font from its OS/2 table, as a fraction of the em."""
    with open(path, "rb") as file:
        data = file.read()
    tables = {}
    for k in range(struct.unpack_from(">H", data, 4)[0]):
        tag, _, offset, _ = struct.unpack_from(">4s3I", data, 12 + 16 * k)
        tables[tag] = offset
    em = struct.unpack_from(">H", data, tables[b"head"] + 18)[0]
    return struct.unpack_from(">h", data, tables[b"OS/2"] + 86)[0] / em
