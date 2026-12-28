"""The thumbnail of a song: a frame of its background with the title in the middle and the name of the artist in a corner.

The title has the same size and stands at the same place in every song, so that the thumbnails look like a series: it is
the background that is composed around it. It is drawn as one more word of the scene, lit by its sky and behind its snow
or its sand.
"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ..geometry import CX, frame, W
from ..script import SECTIONS
from ..text.fonts import FONTS
from ..text.masks import PADDING, split_rows, stack_rows, TITLE_FONT, X_HEIGHT
from .core import color, DEVICE, gaussian_blur

TITLE = dict(x_height=108, stroke=2.5, baseline=625)
ARTIST = dict(x_height=21, stroke=0.35, baseline=1026, left=56)
LEADING = 2.6 * X_HEIGHT
MARGIN = 24
OVERSAMPLING = 2
EXPOSURE = 1.02
LARGEST_JPEG = 1_950_000


def write(text, height, x_height, stroke, baseline, left=None, widths=(W,)):
    """Ink of a text on the first ``height`` rows of pixels of the frame.

    Its last row stands on the ``baseline``, or higher when a letter would reach the bottom, and it is centred, unless it
    starts at ``left``. ``widths`` says how wide it can be with one row, with two and so on: it takes as few as it can,
    and it only gets smaller when it does not fit in the most that it can take.
    """
    words, scale = text.split() or [text], frame.density * OVERSAMPLING
    factor, ink = x_height * scale / X_HEIGHT / FONTS[TITLE_FONT].size, stroke * scale * 92 / X_HEIGHT
    for count, width in enumerate(widths[: len(words)], 1):
        rows = split_rows(words, count)
        image, base = stack_rows(rows, factor, ink, LEADING)
        if image.width <= width * scale:
            break
    else:
        shrink = width * scale / image.width
        image, base = stack_rows(rows, factor * shrink, ink * shrink, LEADING)
    y = min(baseline * scale - base, height * OVERSAMPLING - MARGIN * scale - image.height)
    x = CX * scale - image.width / 2 if left is None else left * scale - PADDING
    canvas = Image.new("L", (frame.width * OVERSAMPLING, height * OVERSAMPLING))
    canvas.paste(image, (round(x), round(y)))
    return torch.from_numpy(np.array(canvas.reduce(OVERSAMPLING))).to(DEVICE).float()[None] / 255


def luminance(img):
    return (img * color(0.2126, 0.7152, 0.0722)).sum(0, keepdim=True)


@dataclass(frozen=True)
class Look:
    """How a picture is graded, in linear light.

    ``contrast`` spreads the light around the level ``pivot``. ``shadows`` and ``lights`` are the tints of what is much
    darker and much brighter than ``split``.
    """

    gain: float = 1.0
    contrast: float = 1.0
    pivot: float = 0.25
    saturation: float = 1.0
    shadows: tuple = (1.0, 1.0, 1.0)
    lights: tuple = (1.0, 1.0, 1.0)
    split: float = 0.1

    def grade(self, img):
        img = img.clamp(min=0) * self.gain
        level = luminance(img)
        img = level + (img - level) * self.saturation
        bright = level / (level + self.split)
        img = img * (color(*self.shadows) * (1 - bright) + color(*self.lights) * bright)
        return img.clamp(min=0) * (level.clamp(min=1e-5) / self.pivot) ** (self.contrast - 1)


class Card:
    """The title in the place of the words of the song, still and without a reflection."""

    def __init__(self, ink, light):
        self.layers = torch.zeros(2, 4, *ink.shape[1:], device=DEVICE)
        self.layers[0] = torch.cat((ink * color(*light), ink))

    def draw(self, t, heat):
        return self.layers

    def find(self, effect):
        return []


class Thumbnail:
    """What turns the scene of a background under the stars into a thumbnail, which is its ``frame``.

    Each background extends it together with its own ``Scene``. ``CURVES`` are the values that some curves have here,
    whatever the song does, and ``TILT`` is the angle of the camera. ``INK`` is the light of the title, ``WIDTHS`` the
    room that it has with one row and with two, and ``LOOK`` grades the picture once the title is in it.
    """

    CURVES = {}
    TILT = 0.0
    INK = 1.0, 0.96, 0.88
    WIDTHS = 1240, 1240
    LOOK = Look()

    def __init__(self, project, verses, timeline):
        super().__init__(project, verses, timeline)
        self.lyrics = Card(write(project.title, self.lyrics.shapes.rows, widths=self.WIDTHS, **TITLE), self.INK)
        self.signature = write(project.artist, frame.height, **ARTIST) if project.artist else None
        self.curves = self.curves | {name: [(0.0, value)] for name, value in self.CURVES.items()}
        self.titles, self.blackouts, timeline.shooting_stars = [], [], []
        self.angles[:] = self.TILT
        self.lens.steady = True

    def moment(self):
        """Second of the song that is drawn when nobody chooses one: the middle of its longest section among the most intense."""
        _, start, end = max(self.timeline.spans, key=lambda span: (SECTIONS.index(span[0]), span[2] - span[1]))
        return (start + end) / 2

    def soften(self, glow):
        """Change the light of the glow of the lens."""
        return glow

    def sign(self, img):
        """Write the name of the artist over a soft shadow."""
        if self.signature is None:
            return img
        shadow = (gaussian_blur(self.signature, 7, 7) * 2.4).clamp(max=1) * 0.70
        return img * (1 - shadow) * (1 - 0.95 * self.signature) + 0.80 * self.signature

    def frame(self, t, deep=False):
        return self.lens.develop(self.sign(self.LOOK.grade(self.draw(t))), EXPOSURE, deep, self.soften)


def save_thumbnail(pixels, output):
    """Write the picture as a PNG and as the best JPEG that every video site accepts, and return both paths."""
    image, exact, light = Image.fromarray(pixels), output.with_suffix(".png"), output.with_suffix(".jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(exact, optimize=True)
    for quality in range(96, 58, -2):
        image.save(light, quality=quality, subsampling=0, optimize=True, progressive=True)
        if light.stat().st_size <= LARGEST_JPEG:
            break
    return exact, light
