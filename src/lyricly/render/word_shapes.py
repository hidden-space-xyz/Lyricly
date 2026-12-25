"""Drawing of one word: where it is, how it is turned and which looks it has."""

import math

import torch

from ..geometry import frame
from .core import DEVICE, gaussian_blur
from .kernels import load
from .word_looks import Ink, LOOKS, Patch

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
        names = ["warp", "shatter", "fly", *(f"{look.key}_{stage}" for look in (Ink, *LOOKS) for stage in look.stages)]
        kernels = dict(zip(names, load("looks", *names, LENS=LENS, SMEAR_STEPS=round(56 * max(1.0, frame.density)))))
        self.warp_kernel, self.ink = kernels["warp"], Ink(kernels, soft_noise, fine_noise)
        self.looks = [look(kernels, soft_noise, fine_noise) for look in LOOKS]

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

    def warp(self, p, q, t, rot, cx, cy, x0, y0, columns, rows):
        """Find the point of the word that each pixel sees when it moves, turns or stretches."""
        size, g = (rows, columns), math.radians(rot)
        patch = Patch(*(torch.empty(*planes, *size, device=DEVICE) for planes in ((2,), (), (3,))), t, rot, cx - x0 / frame.density, cy - y0 / frame.density)
        axis, angle = q["turn"] or (None, 0.0)
        cosine, light = math.cos(angle), q["light"] * (0.40 + 0.60 * abs(math.cos(angle)))
        self.warp_kernel(
            *size, patch.place, patch.ink, patch.color, p["measures"], q["color"], *size, patch.left, patch.top, math.cos(g), math.sin(g),
            (None, "x", "y").index(axis), math.copysign(max(abs(cosine), 0.02), cosine), math.sin(angle), float(q["skew"]), float(q["sx"]), float(q["sy"]), float(light),
        )
        return patch

    def soften(self, q, a, blur):
        """Blur a word that is out of focus or moving fast."""
        if blur > 0.3 or q["blur_x"] > 0.5:
            return gaussian_blur(a[None], max(math.hypot(blur, q["blur_x"]), 0.2), max(blur, 0.2))[0] * (1 + 0.03 * blur + 0.012 * q["blur_x"])
        return a

    def paint(self, layers, drawing, alpha, mirror_alpha):
        """Composite a word over the layer of the words and over the layer of their reflection."""
        (rows, columns), a, c, light = drawing
        self.paint_kernel(*a.shape, layers, a.contiguous(), c.contiguous(), int(c.shape[-1] > 1), *a.shape, rows.start, columns.start, *layers.shape[2:], float(light), float(alpha), float(mirror_alpha))

    def trace(self, p, q, t):
        """Return the region, the opacity, the colour and the light of a word, or ``None`` when it is off screen."""
        blur, rot = q["blur"] * (0.6 + 0.4 * p["unit"]), q["rot"] + p["tilt"]
        q = {**q, "sx": max(q["sx"], 0.05), "sy": max(q["sy"], 0.05)}
        looks = [look for look in self.looks if look.active(q)]
        cx, cy, x0, x1, y0, y1 = self.bounds(p, q, looks, blur, rot)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        region = slice(y0, y1), slice(x0, x1)
        if not q["turn"] and all(look.plain for look in looks):
            a = self.plain(p, q, rot, cx, cy, x0, y0, x1 - x0, y1 - y0)
            return region, self.soften(q, a, blur), q["color"], q["light"]
        patch = self.warp(p, q, t, rot, cx, cy, x0, y0, x1 - x0, y1 - y0)
        for look in looks:
            look.run("bend", p, q, patch)
        next((look for look in looks if "read" in look.stages), self.ink).run("read", p, q, patch)
        for look in looks:
            look.run("tint", p, q, patch)
        patch.ink = self.soften(q, patch.ink, blur)
        for look in looks:
            look.run("finish", p, q, patch)
        return region, patch.ink, patch.color, 1.0
