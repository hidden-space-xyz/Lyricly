"""The firs on both sides of the snowfield, loaded with snow and bent by the wind."""

import math

import numpy as np
import torch
from PIL import Image, ImageDraw

from ...geometry import FOCAL, frame
from ...render.core import DEVICE

SPRITE = 1500
ASPECT = 0.62
TALL = 13.0
FURTHEST = 62.0
TREES = (
    (-985, -62, 610, 0),
    (-842, -64, 372, 1),
    (-742, -62, 236, 2),
    (-893, -50, 268, 3),
    (-668, -60, 142, 4),
    (1000, -48, 540, 3),
    (872, -56, 402, 4),
    (781, -54, 214, 0),
    (925, -42, 250, 2),
    (706, -58, 158, 1),
)


def draw_bough(r, needles, snow, x, y, side, length, droop, thick, load):
    """Draw a hanging branch from the trunk to its tip, over the ones that are already there."""
    count = max(5, int(length / 7))
    v = np.linspace(0, 1, count + 1)
    spine_x = x + side * length * v
    spine_y = y + length * (droop * v + 0.10 * v**2) + r.normal(0, 0.012 * length + 0.6, count + 1) * v
    body = thick * (0.35 + 0.65 * np.sin(np.pi * np.clip(0.18 + 0.80 * v, 0, 1)) ** 0.8) * (1 - 0.55 * v)
    fringe = body * np.where(np.arange(count + 1) % 2, 1.0, 0.45) * r.uniform(0.75, 1.35, count + 1)
    upper = list(zip(spine_x, spine_y))
    lower = [(a + side * 0.30 * f, b + f) for a, b, f in zip(spine_x, spine_y, fringe)]
    tip = [(spine_x[-1] + side * 0.05 * length, spine_y[-1] + 0.05 * length)]
    outline = upper + tip + lower[::-1]
    needles.polygon(outline, fill=255)
    snow.polygon(outline, fill=0)
    cover = load * body * r.uniform(0.30, 0.62, count + 1) * np.clip(1.25 - 0.5 * v, 0, 1)
    cover *= np.clip(r.normal(0.8, 0.45, count + 1), 0, 1.3)
    snow.polygon([(a, b - 0.10 * c) for (a, b), c in zip(upper, cover)] + [(a, b + c) for (a, b), c in zip(upper, cover)][::-1], fill=int(r.uniform(165, 255)))


def draw_fir(seed):
    """Draw a fir as two images: its silhouette and the snow that rests on its branches."""
    r = np.random.default_rng(seed)
    height, width = SPRITE, round(SPRITE * ASPECT)
    images = Image.new("L", (width, height)), Image.new("L", (width, height))
    needles, snow = (ImageDraw.Draw(image) for image in images)
    middle, top, foot = width / 2, 26.0, height - 4.0
    bend, fullness = r.uniform(-14, 14), r.uniform(0.34, 0.42)
    needles.polygon([(middle + bend * 0.2 - 2, top - 20), (middle + bend * 0.2 + 2, top - 20), (middle + 15, foot), (middle - 15, foot)], fill=255)
    levels, y = [], top
    while y < foot - 0.035 * height:
        u = (y - top) / (foot - top)
        levels.append((y, u, r.uniform(0.80, 1.08)))
        y += 9 + 30 * u**0.8
    for y, u, vigor in reversed(levels):
        reach = (width * fullness * u**0.86 + 7) * vigor
        angles = r.permutation(np.linspace(-1.45, 1.45, 5 + int(8 * u)) + r.normal(0, 0.12, 5 + int(8 * u)))
        for a in sorted(angles, key=lambda angle: -abs(angle)):
            across, ahead = abs(math.sin(a)), math.cos(a)
            x = middle + bend * math.sin(3 * u)
            length = max(6.0, reach * (0.16 + 0.84 * across) * r.uniform(0.80, 1.08))
            droop = 0.30 + 0.24 * u + 0.55 * ahead**2 + r.uniform(-0.07, 0.07)
            draw_bough(r, needles, snow, x, y + 10 * u * ahead, 1 if a > 0 else -1, length, droop, 8 + 58 * u**0.75, r.uniform(0.5, 1.0))
    return images


class Trees:
    """Firs of several sizes. ``table`` has, for each one, its foot, its size, where its image starts, the size of the image, its phase and its distance."""

    def __init__(self):
        sprites = [draw_fir(60 + k) for k in range(5)]
        table, images, offset = [], [], 0
        for k, (x, foot, height, sprite) in enumerate(sorted(TREES, key=lambda tree: tree[2])):
            size = max(4, frame.pixels(height * ASPECT)), max(4, frame.pixels(height))
            images += [torch.from_numpy(np.asarray(layer.resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255).flatten() for layer in sprites[sprite]]
            table.append((x, foot, height, height * ASPECT, offset, size[1], size[0], 1.7 * k, min(FURTHEST, TALL * FOCAL / height)))
            offset += 2 * size[0] * size[1]
        self.table = torch.tensor(table, device=DEVICE, dtype=torch.float32)
        self.images = torch.cat(images).to(DEVICE)
