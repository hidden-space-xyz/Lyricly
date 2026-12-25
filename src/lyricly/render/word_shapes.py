"""Drawing of one word: where it is, how it is turned and which looks it has."""

import math

import torch

from ..geometry import frame
from .core import DEVICE, gaussian_blur, pixel_centers
from .kernels import load
from .word_looks import LOOKS, Patch, read_ink

LENS = 1300.0
NEUTRAL = dict(
    dx=0.0, dy=0.0, sx=1.0, sy=1.0, rot=0.0, skew=0.0, turn=None, blur=0.0, blur_x=0.0, alpha=1.0, mirror_alpha=1.0, light=1.0,
) | {look.key: look.neutral for look in LOOKS}


class WordShapes:
    """Turn the state of a word into pixels.

    The state is a copy of ``NEUTRAL`` in which the animations have changed some values. The words fade out just
    above the height ``floor`` of the frame.
    """

    def __init__(self, fine_noise, soft_noise, floor):
        self.rows = frame.rows_above(floor)
        self.letter, self.paint_kernel = load("words", "letter", "paint", FLOOR=floor)
        self.looks = [look(soft_noise, fine_noise) for look in LOOKS]

    def bounds(self, p, q, looks, blur, rot):
        """Centre of a word and region of the frame, in pixels, that it can touch in its current state."""
        height, width = p["height"], p["width"]
        cx, cy = p["cx"] + q["dx"], p["y"] - p["pivot"] + q["dy"]
        margin = 36 + 3 * blur + 2.6 * q["blur_x"] + abs(q["skew"]) * height * 0.7 + abs(rot) * width / 105
        left, right, up, low = (sum(sides) for sides in zip((margin,) * 4, *(look.margins(p, q) for look in looks)))
        if q["turn"]:
            left, right, up, low = left + 0.25 * width, right + 0.25 * width, up + 0.25 * height, low + 0.25 * height
        s = frame.density
        x0, x1 = max(0, int((cx - width / 2 * q["sx"] - left) * s)), min(frame.width, int((cx + width / 2 * q["sx"] + right) * s) + 1)
        y0 = max(0, int((cy - (p["base"] - p["pivot"]) * q["sy"] - up) * s))
        y1 = min(self.rows, int((cy + (height - p["base"] + p["pivot"]) * q["sy"] + low) * s) + 1)
        return cx, cy, x0, x1, y0, y1

    def spin(self, x, y, turn):
        """Undo a rotation in perspective around the vertical or the horizontal axis."""
        axis, angle = turn
        if axis == "x":
            y, x = self.spin(y, x, ("y", angle))
            return x, y
        c, s = math.cos(angle), math.sin(angle)
        c = math.copysign(max(abs(c), 0.02), c)
        plane = x * LENS / (LENS * c - x * s)
        return plane, y * (LENS + plane * s) / LENS

    def plain(self, p, q, rot, cx, cy, x0, y0, columns, rows):
        """Draw a word that only moves, turns, stretches or is being written."""
        g = math.radians(rot)
        tip = -0.35 * p["x_height"] + (p["width"] + 0.9 * p["x_height"]) * q["write"] if q["write"] < 1.12 else 1e5
        a = torch.empty(rows, columns, device=DEVICE)
        self.letter(
            rows, columns, a, p["img"], *p["img"].shape[1:], rows, columns, y0, x0, float(cx), float(cy), math.cos(g), math.sin(g),
            float(q["skew"]), float(q["sx"]), float(q["sy"]), p["width"] / 2, float(p["base"] - p["pivot"]), float(tip),
        )
        return a

    def soften(self, q, a, blur):
        """Blur a word that is out of focus or moving fast."""
        if blur > 0.3 or q["blur_x"] > 0.5:
            return gaussian_blur(a[None], max(math.hypot(blur, q["blur_x"]), 0.2), max(blur, 0.2))[0] * (1 + 0.03 * blur + 0.012 * q["blur_x"])
        return a

    def paint(self, layers, drawing, alpha, mirror_alpha):
        """Composite a word over the layer of the words and over the layer of their reflection."""
        (rows, columns), a, c = drawing
        self.paint_kernel(*a.shape, layers, a.contiguous(), c.contiguous(), int(c.shape[-1] > 1), *a.shape, rows.start, columns.start, *layers.shape[2:], float(alpha), float(mirror_alpha))

    def trace(self, p, q, t):
        """Return the region, the opacity and the colour of a word, or ``None`` when it is off screen."""
        blur, rot = q["blur"] * (0.6 + 0.4 * p["unit"]), q["rot"] + p["tilt"]
        q = {**q, "sx": max(q["sx"], 0.05), "sy": max(q["sy"], 0.05)}
        looks = [look for look in self.looks if look.active(q)]
        cx, cy, x0, x1, y0, y1 = self.bounds(p, q, looks, blur, rot)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        region = slice(y0, y1), slice(x0, x1)
        if not q["turn"] and all(look.plain for look in looks):
            a = self.plain(p, q, rot, cx, cy, x0, y0, x1 - x0, y1 - y0)
            return region, self.soften(q, a, blur), q["color"] * q["light"]
        ey, ex = torch.meshgrid(pixel_centers(y1 - y0, y0) - cy, pixel_centers(x1 - x0, x0) - cx, indexing="ij")
        x, y, c = ex, ey, q["color"] * q["light"]
        if rot:
            g = math.radians(rot)
            x, y = x * math.cos(g) + y * math.sin(g), y * math.cos(g) - x * math.sin(g)
        if q["turn"]:
            x, y = self.spin(x, y, q["turn"])
            c = c * (0.40 + 0.60 * abs(math.cos(q["turn"][1])))
        x = (x + q["skew"] * y) / q["sx"] + p["width"] / 2
        y = y / q["sy"] + p["base"] - p["pivot"]
        patch = Patch(x, y, ex, ey, rot, t, c)
        for look in looks:
            look.bend(p, q, patch)
        next((look.read for look in looks if look.read), read_ink)(p, q, patch)
        for look in looks:
            look.tint(p, q, patch)
        patch.a = self.soften(q, patch.a, blur)
        for look in looks:
            look.finish(p, q, patch)
        return region, patch.a, patch.c
