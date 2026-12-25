"""Fit the rows of each verse inside the area that the background leaves them, as large as they can be."""

import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..errors import LyriclyError
from ..geometry import CX
from ..project import write_json
from .masks import X_HEIGHT

STEP = 5
HALF_HEIGHT = 700
CLEARANCE = 27
MARGIN = 40
SPARE = 25
WORD_GAP = 0.56
MIN_X_HEIGHT = 44
MAX_X_HEIGHT = 168
TILTS = {"SOFT": 0.0, "NORMAL": 0.0, "INTENSE": 0.0, "VERY INTENSE": -1.0}


def read_gray(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


class Line:
    """A row of words with the outline of its ink, used to pack rows tightly."""

    def __init__(self, words, x_height):
        self.words = words
        pen = 0.0
        for p in words:
            p["left"] = pen + p["x"]
            pen += p["advance"] + WORD_GAP * x_height
        left = min(p["left"] for p in words)
        right = max(p["left"] + p["img"].shape[1] for p in words)
        self.width = right - left
        n = math.ceil(self.width / STEP) + 1
        ink = np.zeros((2 * HALF_HEIGHT, n), bool)
        for p in words:
            p["left"] -= left + self.width / 2
            rows, columns = np.nonzero(p["img"] > 90)
            ink[rows + HALF_HEIGHT - p["base"], ((columns + p["left"] + self.width / 2) / STEP).astype(int)] = True
        inked = ink.any(0)
        self.x = ((np.arange(n) + 0.5) * STEP - self.width / 2)[inked]
        self.ascent = (HALF_HEIGHT - ink.argmax(0))[inked].astype(float)
        self.descent = (HALF_HEIGHT - 1 - ink[::-1].argmax(0))[inked].astype(float)
        accented = [p for p in words if p["kind"] != "base"]
        self.weight = 1.45 if len(accented) == len(words) else 1.12 if accented else 1.0

    def profile(self, which, scale, grid, reach):
        """Outline of the row above or below its baseline, over a grid and widened by ``reach`` cells."""
        y = np.full(len(grid), -1e9)
        x = np.round((self.x * scale - grid[0]) / STEP).astype(int)
        np.maximum.at(y, x.clip(0, len(grid) - 1), getattr(self, which) * scale)
        for d in range(1, reach + 1):
            y = np.maximum(y, np.maximum(np.roll(y, 1), np.roll(y, -1)))
        return y

    def fits(self, area, scale, y):
        """Tell whether the row stays inside the area and above its floor."""
        top, bottom = area.floor - y + self.ascent * scale, area.floor - y - self.descent * scale
        return bool(area.contains(self.x * scale, top, MARGIN).all() and (bottom > 0).all())


def stack_lines(area, lines, strength, x_height, gap):
    """Pile the rows up from the floor, each as large as the area allows; ``None`` if they do not fit."""
    reach = STEP * math.ceil((area.half_width + SPARE) / STEP)
    grid = np.arange(-reach, reach + 1, STEP, dtype=float)
    placed, ceiling = [], None
    for r in reversed(lines):

        def place(scale):
            if ceiling is None:
                return area.floor - CLEARANCE - max(r.descent.max() * scale, 0.10 * x_height * scale)
            y = float((ceiling - r.profile("descent", scale, grid, 3)).min()) - gap
            return min(y, placed[-1][1] - x_height * (1.62 * placed[-1][0] + 0.16 * scale))

        a, b = 0.12, min(strength * r.weight, MAX_X_HEIGHT / x_height)
        if r.fits(area, b, place(b)):
            a = b
        else:
            for _ in range(11):
                m = (a + b) / 2
                a, b = (m, b) if r.fits(area, m, place(m)) else (a, m)
        y = place(a)
        if not r.fits(area, a, y):
            return None
        placed.append((a, y))
        raised = y - r.profile("ascent", a, grid, 3)
        ceiling = raised if ceiling is None else np.minimum(ceiling, raised)
    return placed[::-1]


def compose(area, words, x_height):
    """Try row groupings, gaps and sizes, and keep the arrangement that fills the area best."""
    last = words[-1]["line"]
    break_at = next((p["line"] for p in words if p["half"] == 1), 0)
    options = [{}, {k: k - 1 for k in range(break_at + 1, last + 1)}, {1: 0} if break_at > 1 else {}]
    best = (-1e9, None, None)
    for merge in options[: 1 if last < 3 else 3]:
        groups = {}
        for p in words:
            groups.setdefault(merge.get(p["line"], p["line"]), []).append(p)
        lines = [Line([dict(p) for p in g], x_height) for g in groups.values()]
        for gap in (8, 16, 28, 42):
            for strength in np.linspace(0.30, 1.05, 26):
                placed = stack_lines(area, lines, strength, x_height, gap)
                if placed is None:
                    continue
                scale = np.array([e for e, _ in placed])
                filled = sum(e * e * r.width for e, r in zip(scale, lines)) * x_height
                peak = area.floor - placed[0][1] + (lines[0].ascent * scale[0]).max()
                gaps = np.diff([y for _, y in placed]) / (x_height * (scale[1:] + 0.35 * scale[:-1]))
                score = math.log(filled) + 0.55 * np.log(scale).mean() - 0.7 * np.log(scale).std() - 0.55 * (gaps.std() if len(gaps) else 0.0)
                score -= 3.0 * max(0.0, 0.84 - peak / area.height) + 14.0 * np.clip(MIN_X_HEIGHT / x_height - scale, 0, None).sum()
                if score > best[0]:
                    best = (score, lines, placed)
    if best[1] is None:
        raise LyriclyError(f"this verse does not fit, split it: {' '.join(p['text'] for p in words)}")
    return best[1], best[2]


def solve(task):
    """Lay out one verse and return the position, the size and the row of each word."""
    area, words, section, folder = task
    for p in words:
        p["img"] = read_gray(Path(folder) / p["file"])
    lines, placed = compose(area, words, X_HEIGHT)
    tilt = TILTS[section]
    result = []
    for n, (line, (scale, y)) in enumerate(zip(lines, placed)):
        for p in line.words:
            cx = CX + (p["left"] + p["img"].shape[1] / 2) * scale
            result.append(
                {
                    "file": p["file"],
                    "cx": round(cx, 2),
                    "y": round(y + math.tan(math.radians(tilt)) * (cx - CX), 2),
                    "scale": round(scale, 4),
                    "base": p["base"],
                    "x_height": round(X_HEIGHT * scale, 1),
                    "tilt": tilt,
                    "line": n / max(len(lines) - 1, 1),
                }
            )
    return result


def lay_out(project, verses, masks):
    """Fit every verse in its place and write the position of its words to ``layout.json``."""
    area = project.background.AREA
    tasks = [(area, [dict(p, **q) for p, q in zip(v["words"], row)], v["section"], str(project.words)) for v, row in zip(verses, masks)]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        layout = list(pool.map(solve, tasks))
    write_json(project.words / "layout.json", layout)
    return layout
