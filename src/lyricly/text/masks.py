"""Draw every word of the script, and the title, as grayscale masks at a large size."""

import math
from itertools import combinations

from PIL import Image, ImageChops, ImageDraw, ImageFont, features

from ..errors import LyriclyError
from ..project import write_json
from .fonts import FLOURISHES, FONTS, SHOUT, x_height_ratio

X_HEIGHT = 150
PADDING = 6
LIGATURES_OFF = ["-dlig", "-hlig"]
TITLE_FONT = "parisienne"
TITLE_LEADING = 300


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


def split_rows(words, count):
    """Share the words between some rows, with the longest one as short as possible."""
    cuts = [(0, *middle, len(words)) for middle in combinations(range(1, len(words)), count - 1)]
    options = [[" ".join(words[a:b]) for a, b in zip(cut, cut[1:])] for cut in cuts]
    return min(options, key=lambda rows: max(map(len, rows)))


def stack_rows(rows, factor=1.0, ink=0.0, leading=TITLE_LEADING):
    """Draw rows of text centred one below the other and return the image and the row of the last baseline.

    The strokes are as thin as a large size allows, unless they get some ``ink``.
    """
    drawings = [draw_word(row, TITLE_FONT, factor, ink - FONTS[TITLE_FONT].ink) for row in rows]
    tops = [round(k * leading * factor) - base for k, (_, _, _, base) in enumerate(drawings)]
    images = [image for image, *_ in drawings]
    top, bottom = min(tops), max(y + image.height for y, image in zip(tops, images))
    canvas = Image.new("L", (max(image.width for image in images), bottom - top))
    for y, image in zip(tops, images):
        x = (canvas.width - image.width) // 2
        box = x, y - top, x + image.width, y - top + image.height
        canvas.paste(ImageChops.lighter(canvas.crop(box), image), box)
    return canvas, tops[-1] + drawings[-1][3] - top


def draw_title(title, width, height, x_height):
    """Draw the title in up to three rows, as large as the limits allow, and return the image and its scale."""
    words, best, scale = title.split() or [title], None, 0.0
    for count in range(1, min(3, len(words)) + 1):
        image, _ = stack_rows(split_rows(words, count))
        fitted = min(width / image.width, height / image.height, x_height / X_HEIGHT)
        if fitted > 1.15 * scale:
            best, scale = image, fitted
    return best, scale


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
