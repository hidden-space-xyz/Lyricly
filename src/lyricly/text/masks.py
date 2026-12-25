"""Draw every word of the script as a grayscale mask at a large size."""

import math

from PIL import Image, ImageDraw, ImageFont, features

from ..errors import LyriclyError
from ..project import write_json
from .fonts import FLOURISHES, FONTS, SHOUT, x_height_ratio

X_HEIGHT = 150
PADDING = 6
LIGATURES_OFF = ["-dlig", "-hlig"]


def word_style(word, font, turn):
    """Return the font name, the size factor, the extra ink and the text that a word is drawn with."""
    kind = word["kind"]
    if kind == "script":
        return [name for name in FLOURISHES if name != font][turn % 3], 1.12, 0.0, word["text"]
    if kind == "shout":
        return SHOUT, 1.14, 0.0, word["text"].upper()
    if kind == "accent":
        return font, 1.06, 0.8, word["text"]
    return font, 1.06 if kind == "ice" else 1.0, 0.0, word["text"]


def draw_word(text, name, factor, extra_ink):
    """Draw ``text`` and return the image, its left bearing, its advance and its baseline row."""
    style = FONTS[name]
    font = ImageFont.truetype(style.path, X_HEIGHT * style.size * factor / x_height_ratio(style.path))
    if style.axes:
        font.set_variation_by_axes(list(style.axes))
    options = {"features": LIGATURES_OFF} if features.check("raqm") else {}
    stroke = (style.ink + extra_ink) * X_HEIGHT / 92
    left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=stroke, **options)
    if right <= left or bottom <= top:
        raise LyriclyError(f"the font {name} cannot draw '{text}'")
    x0, y0 = math.floor(left) - PADDING, math.floor(top) - PADDING
    image = Image.new("L", (math.ceil(right) + PADDING - x0, math.ceil(bottom) + PADDING - y0))
    ImageDraw.Draw(image).text((-x0, -y0), text, fill=255, font=font, anchor="ls", stroke_width=stroke, **options)
    return image, x0, font.getlength(text, **options), -y0


def draw_masks(project, verses):
    """Write one PNG per word and return their measures, grouped by verse."""
    project.words.mkdir(parents=True, exist_ok=True)
    for old in project.words.glob("*.png"):
        old.unlink()
    masks = []
    for k, verse in enumerate(verses):
        row = []
        for j, word in enumerate(verse["words"]):
            name, factor, extra_ink, text = word_style(word, verse["fonts"][word["half"]], k + word["half"])
            image, x, advance, base = draw_word(text, name, factor, extra_ink)
            file = f"v{k:03d}_{j:02d}.png"
            image.save(project.words / file)
            row.append({"file": file, "x": x, "advance": round(advance, 2), "base": base})
        masks.append(row)
    write_json(project.words / "masks.json", masks)
    return masks
