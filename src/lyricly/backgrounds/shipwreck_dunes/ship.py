"""The ship: a sound hull at the beginning, which the wind and the storms take apart plank by plank until its bones."""

import math

import numpy as np
import torch

from ...easing import mix, smoothstep
from ...geometry import TICKS
from ...render.core import DEVICE
from .debris import CAPPED, Piece
from .plan import (
    axes, BEAM, DECK_DROP, DECK_PIECES, DECK_ROWS, DECK_WIDTH, DEPTH, HALF, HULL_BASE, HULL_COLUMNS, HULL_LEFT, HULL_RISE, HULL_ROWS, HULL_STEP, MAST_A, MAST_TOP, PIECES, PLACE, PLANK, RIB_GAP, RIBS, SHELL, SIDES, STRAKES,
)

NEVER = 1e9
STEP = 0.5
UPRIGHT, SLUMPED = 8.0, 14.0
SOUND, WORN = 0.66, 0.03
LOST = 0.76
SNAP = 0.35
SHAKING = 2.2
BROKEN_RIBS = 0.55
WHOLE_RIB = 0.97
PINE = 420.0
SPOUTS = ((-6.9, 0.98, 1.03), (-4.7, 0.99, 1.03), (-2.3, 0.80, 0.30), (0.4, 0.80, 0.15), (2.4, 0.99, 1.03), (5.0, 0.80, 0.40), (6.7, 0.99, 1.03), (7.9, 0.99, 1.03), (9.2, 0.99, 1.03), (10.5, 0.98, 1.03))
A, B, C = np.eye(3)
FORE = np.array([5.9, 0.0, 1.45]) / math.hypot(5.9, 1.45)
PARTS = {
    "roof": dict(share=0.30, center=(-8.7, 0.0, 1.55), size=(1.56, 1.42, 0.045), along=A, wide=B, held=A, out=C, opening=0),
    "near wall": dict(share=0.46, center=(-8.7, -1.22, 0.72), size=(1.35, 0.72, 0.035), along=A, wide=C, held=-C, out=-B, opening=1),
    "hatch": dict(share=0.52, center=(-0.7, 0.0, 0.375), size=(1.1, 0.9, 0.04), along=A, wide=B, held=A, out=C, opening=0),
    "front wall": dict(share=0.60, center=(-7.38, 0.0, 0.72), size=(1.25, 0.72, 0.035), along=B, wide=C, held=-C, out=A, opening=2),
    "sprit": dict(share=0.68, center=(HALF + 1.61, 0.0, None), size=(1.94, 0.11, 0.11), along=FORE, wide=B, held=-FORE, out=-B, opening=0),
    "far wall": dict(share=0.74, center=(-8.7, 1.22, 0.72), size=(1.35, 0.72, 0.035), along=A, wide=C, held=-C, out=B, opening=1),
    "back wall": dict(share=0.74, center=(-10.02, 0.0, 0.72), size=(1.25, 0.72, 0.035), along=B, wide=C, held=-C, out=A, opening=3),
}
FIXED = ((-10.1, -7.3, 1.25), (-1.8, 0.4, 0.90))
FLAGS = {"near wall": 1, "front wall": 2, "far wall": 4, "roof": 8, "hatch": 16, "back wall": 32}


def sheer(a):
    """Height of the bulwark, as in ``ship.cu``."""
    s = a / HALF
    return DEPTH * (1 + 0.17 * s * s + 0.09 * s)


class Ship:
    """The state of every part of the ship along the song.

    ``damage_at`` is a function that says how much of what will be lost has already been lost at an instant, from 0 to
    1, and ``bury`` one that gives, for some points, the height of the sand at every ``STEP`` seconds. ``pieces`` has
    everything that comes loose, as it is when it breaks: what happens to it afterwards is in ``debris.py``.
    """

    def __init__(self, loft, bury, timeline, damage_at, rhythm, speed):
        hull = torch.empty(4, HULL_ROWS, HULL_COLUMNS, device=DEVICE)
        loft(HULL_ROWS, HULL_COLUMNS, hull, HULL_ROWS, HULL_COLUMNS)
        self.hull, self.table = hull, hull.cpu().numpy()
        self.place, self.random = np.array(PLACE), np.random.default_rng(31)
        self.damage_at = damage_at
        self.lay_planks()
        self.schedule(bury, timeline, rhythm)
        self.pieces = [self.board_piece(k, speed) for k in np.argsort(self.torn) if self.torn[k] < NEVER] + [self.part_piece(name, speed) for name in PARTS]
        self.pieces += [self.rib_piece(side, k, speed) for side, k in np.argwhere(self.rib_times < NEVER)]
        self.leaks = np.array([self.on_hull(a, height * sheer(a), 0, out) for a, height, out in SPOUTS])
        self.widths = 0.03 + 0.07 * self.random.random(len(SPOUTS))
        self.tempers = self.random.random(len(SPOUTS))

    def axes(self, t, shiver=0.0):
        """Rows of the rotation into the axes of the ship, which leans more the more it has lost."""
        return np.array(axes(mix(UPRIGHT, SLUMPED, smoothstep(0.1, 1.0, self.damage_at(t))) + shiver))

    def land(self, point, t):
        """Turn a point of the ship into one of the desert."""
        return self.place + np.asarray(point) @ self.axes(t)

    def spouts(self, t):
        """Where the sand that the wind leaves on the ship pours down."""
        return self.land(self.leaks, t)

    def read(self, plane, a, c):
        column = min(max(round((a - HULL_LEFT) / HULL_STEP - 0.5), 0), HULL_COLUMNS - 1)
        row = min(max(round((c - HULL_BASE) / HULL_RISE - 0.5), 0), HULL_ROWS - 1)
        return float(self.table[plane, row, column])

    def on_hull(self, a, c, side, out=1.0):
        """Point of the side of the ship at the height ``c``; ``out`` is its distance to the keel as a fraction."""
        return np.array([a, (1 if side else -1) * out * max(self.read(0, a, c), 0.05), c])

    def at_strake(self, a, strake, side):
        column = min(max(round((a - HULL_LEFT) / HULL_STEP - 0.5), 0), HULL_COLUMNS - 1)
        c = HULL_BASE + (int(np.searchsorted(self.table[2, :, column], min((strake + 0.5) / STRAKES, 0.995))) + 0.5) * HULL_RISE
        return self.on_hull(a, min(c, sheer(a)), side)

    def lay_planks(self):
        """Lay the planks of the hull and of the deck, and note where each one is."""
        r, rows, spots, frames, sizes, afloat, keys = self.random, [], [], [], [], [], []

        def add(key, points, wide, size, there):
            along = points[2] - points[0]
            along /= max(np.linalg.norm(along), 1e-6)
            wide = wide - along * (wide @ along)
            wide /= max(np.linalg.norm(wide), 1e-6)
            rows.append((0.0, 1.0, 0.0, 0.006 * r.random(), 0.012 * r.random(), 0.15 + 0.85 * r.random()))
            spots.append(points)
            frames.append(np.array([along, wide, np.cross(along, wide)]))
            sizes.append(size)
            afloat.append(there)
            keys.append(key)

        for side, strake, piece in np.ndindex(SIDES, STRAKES, PIECES):
            start = (piece - (0.38 * strake) % 1) * PLANK - HALF
            inner = [min(max(start + u * PLANK, -HALF * 0.97), HALF * 0.97) for u in (0.1, 0.5, 0.9)]
            wide = self.at_strake(inner[1], strake + 0.3, side) - self.at_strake(inner[1], strake - 0.3, side)
            size = (PLANK / 2, 0.5 * self.read(3, inner[1], DEPTH) / STRAKES, 0.036)
            add((side, strake, piece), [self.at_strake(a, strake, side) for a in inner], wide, size, abs(start + PLANK / 2) < HALF - 0.6)
        for row, piece in np.ndindex(DECK_ROWS, DECK_PIECES):
            start, b = (piece - (0.43 * row) % 1) * PLANK - HALF, (row + 0.5 - 0.5 * DECK_ROWS) * DECK_WIDTH
            points = [np.array([a, b, sheer(a) - DECK_DROP]) for a in (start + u * PLANK for u in (0.1, 0.5, 0.9))]
            room = self.read(0, start + PLANK / 2, sheer(start + PLANK / 2) - DECK_DROP)
            add((SIDES, row, piece), points, np.array([0.0, 1.0, 0.0]), (PLANK / 2, DECK_WIDTH / 2, 0.028), abs(b) < room and abs(start + PLANK / 2) < HALF - 1.5)
        self.planks, self.spots, self.frames, self.sizes = np.array(rows, np.float32), np.array(spots), np.array(frames), np.array(sizes)
        self.afloat, self.keys = np.array(afloat), keys
        self.index = {key: k for k, key in enumerate(keys)}
        self.spans = [self.span(k) for k in range(len(keys))]
        self.afloat &= np.array([last - first > 0.35 for first, last in self.spans])

    def neighbors(self, k):
        part, row, piece = self.keys[k]
        for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = self.index.get((part, row + step[0], piece + step[1]))
            if other is not None:
                yield other

    def when(self, share):
        """Moment at which the ship has lost a share of what it will lose."""
        return float(np.interp(share, self.losses, self.moments))

    def schedule(self, bury, timeline, rhythm):
        """Decide what breaks, when and how: with the drums in the intense sections, a few at a time in the others."""
        r, count = self.random, len(self.planks)
        self.moments = np.arange(0, timeline.duration, 0.1)
        self.losses = np.maximum.accumulate([self.damage_at(t) for t in self.moments]) + 1e-7 * self.moments
        self.torn, self.stormy, self.stubs, self.free = np.full(count, NEVER), np.zeros(count, bool), np.zeros(count), np.ones(count)
        section = lambda t: next((name for name, _, end in timeline.spans if t < end), timeline.spans[-1][0])
        points = np.stack([self.land(point, 0.0) for spot in self.spots for point in spot]).reshape(count, 3, 3)
        cover = bury(points.reshape(-1, 3)).reshape(-1, count, 3) - points[None, ..., 1]
        total = round(LOST * sum(self.appeal(k) > -1 for k in range(count) if self.afloat[k]))
        for n in range(total):
            t = self.when((n + 0.5) / total)
            name, step = section(t), min(round(t / STEP), len(cover) - 1)
            stormy = name in ("INTENSE", "VERY INTENSE")
            if stormy:
                t = rhythm.strongest(t, 0.30)
            options = [k for k in range(count) if self.afloat[k] and self.torn[k] == NEVER and self.appeal(k) > -1 and (cover[step, k] < -0.25).all()]
            if stormy:
                options = [k for k in options if (cover[step, k] < -0.75).all()] or options
            if not options:
                break
            chosen = max(options, key=lambda k: self.appeal(k) + 0.24 * min(-cover[step, k].max(), 1.0) + (self.exposure(k) if stormy else 0.08 * (self.keys[k][0] == 0)) + 1.0 * r.random() + 0.26 * sum(self.torn[other] < NEVER for other in self.neighbors(k)))
            self.torn[chosen], self.stormy[chosen] = on_tick(t), stormy
            self.free[chosen] = -1 if stormy or r.random() < 0.5 else 1
            first, last = self.spans[chosen]
            if r.random() < SNAP and last - first > 0.7:
                self.stubs[chosen] = first + r.uniform(0.12, 0.42) if self.free[chosen] < 0 else last - 1 - r.uniform(0.12, 0.42)
        self.parts = {name: on_tick(rhythm.strongest(self.when(part["share"]), 0.5)) for name, part in PARTS.items()}
        self.rib_heights = r.uniform(0.45, 0.80, (SIDES, RIBS))
        self.rib_times = np.array([[self.rib_time(side, k, r.random() < BROKEN_RIBS, r.uniform(0.6, 7.0), timeline.duration) for k in range(RIBS)] for side in range(SIDES)])

    def rib_time(self, side, k, breaks, wait, duration):
        """When the top of a rib breaks off, which can only be after losing all the planks that were nailed to it."""
        a = (k - RIBS // 2) * RIB_GAP
        if not breaks or abs(a) > 0.90 * HALF:
            return NEVER
        last = 0.0
        for strake in range(STRAKES):
            along = (a + HALF) / PLANK + (0.38 * strake) % 1
            plank = self.index.get((side, strake, int(along)))
            if plank is None or self.at_strake(a, strake + 0.5, side)[2] < self.rib_heights[side, k] * sheer(a):
                continue
            stub, u = self.stubs[plank], along % 1
            if self.torn[plank] == NEVER or (stub > 0 and u < stub + 0.05) or (stub < 0 and u > 0.95 + stub):
                return NEVER
            last = max(last, self.torn[plank])
        return on_tick(last + wait) if last + wait < duration - 4 else NEVER

    def appeal(self, k):
        """How easily a plank breaks: first the ones that are seen; the lowest ones and what is under the cabin or the hatch, never."""
        part, row, _ = self.keys[k]
        if part == SIDES:
            (first, b, _), (last, _, _) = self.spots[k][0], self.spots[k][2]
            return -2.0 if any(first < high and last > low and abs(b) < wide + 0.5 * DECK_WIDTH for low, high, wide in FIXED) else 0.10
        if part == 0:
            return -2.0 if row < 4 else 0.22 if row < STRAKES - 2 else 0.05
        return -2.0 if row < 7 else 0.10

    def exposure(self, k):
        """How much a storm prefers a plank: those of the stern, where the wind strikes first."""
        return (0.34, 0.0, 0.15)[self.keys[k][0]] - 0.040 * self.spots[k][1][0]

    def span(self, k):
        """Which part of a plank is on the ship and does not go past its ends."""
        part, row, piece = self.keys[k]
        start = (piece - ((0.43 if part == SIDES else 0.38) * row) % 1) * PLANK - HALF
        inside = []
        for u in np.linspace(0, 1, 43):
            a = start + u * PLANK
            if part == SIDES:
                fits = abs(a) < 0.93 * HALF and abs(self.spots[k][1][1]) < self.read(0, a, sheer(a) - DECK_DROP) - 0.09
            else:
                fits = abs(a) < 0.985 * HALF and abs(self.at_strake(a, row, part)[1]) > 0.10
            if fits:
                inside.append(u)
        return (inside[0], inside[-1]) if inside else (0.0, 0.0)

    def fit(self, k):
        """Three points along the middle of the part of a plank that comes loose."""
        (part, row, piece), (first, last) = self.keys[k], self.spans[k]
        start = (piece - ((0.43 if part == SIDES else 0.38) * row) % 1) * PLANK - HALF
        if self.stubs[k] > 0:
            first = max(first, self.stubs[k])
        elif self.stubs[k]:
            last = min(last, 1 + self.stubs[k])
        points = []
        for u in (0.1, 0.5, 0.9):
            a = start + mix(first, last, u) * PLANK
            points.append(np.array([a, self.spots[k][1][1], sheer(a) - DECK_DROP + 0.05 * (1 - (self.spots[k][1][1] / BEAM) ** 2)]) if part == SIDES else self.at_strake(a, row, part))
        return np.array(points)

    def board_piece(self, k, speed):
        """A plank when it breaks: the storms peel it off against the wind, and in the calm one of its nails gives in."""
        r, (part, row, _), stormy, t = np.random.default_rng(1000 + k), self.keys[k], self.stormy[k], self.torn[k]
        points = self.fit(k)
        deck, turn, wind = part == SIDES, self.axes(t), float(speed[round(t * TICKS)])
        out = C if deck else (1 if part else -1) * B
        wale = not deck and row == STRAKES - 2
        if not deck:
            points = points - (0.0125 if wale else 0.0375) * out
        along = points[2] - points[0]
        chord = np.linalg.norm(along)
        along /= chord
        wide = self.frames[k][1] - along * (self.frames[k][1] @ along)
        frame = framed(along @ turn, wide @ turn)
        bend = float((points[1] - 0.5 * (points[0] + points[2])) @ turn @ frame[2]) / 0.64
        size = np.array([0.5 * chord / 0.8, self.sizes[k][1] - 0.008, 0.0625 if wale else self.sizes[k][2]])
        center = self.place + points[1] @ turn - frame[2] * bend / 3
        held, rise = -self.free[k], (C if stormy else -C) if deck else out
        rate = r.uniform(0.8, 1.2) * (1.6 * (1.2 + 0.055 * wind) if stormy else 0.55)
        if stormy:
            pins, hold, strength, push, opened, gust = [(0.94, -0.7), (0.94, 0.7)], r.uniform(1.0, 2.5), r.uniform(18, 40), 0.12, r.uniform(0.7, 1.9), r.uniform(0.25, 0.60)
        else:
            pins, hold, strength, push, opened, gust = [(0.94, r.uniform(-0.6, 0.6))], r.uniform(0.5, 2.4) if r.random() < 0.65 else r.uniform(4, 18), r.uniform(5, 9), 0.40, 9.0, 0.0
        ends = [0.30 if self.stubs[k] > 0 else 0.05, 0.30 if self.stubs[k] < 0 else 0.05]
        column = min(max(round((points[1][0] - HULL_LEFT) / HULL_STEP - 0.5), 0), HULL_COLUMNS - 1)
        grain = (points[1][0] + (5 if deck else 7) * row, points[1][1] if deck else (row + 0.5) / STRAKES * float(self.table[3, 0, column]))
        return Piece(
            start=round((t + 1e-3) * TICKS), center=center, frame=frame, size=size, density=PINE, bend=bend, pins=[(held * x * size[0], y * size[1]) for x, y in pins], hold=hold, strength=strength, opened=opened,
            kick=swing(frame, -held * size[0] * frame[0], rise @ turn, rate), push=push, gust=gust, ends=ends, grain=grain, kind=11 if deck else 9 if wale else 1, opening=CAPPED if not deck and row == STRAKES - 1 else 0,
            shade=self.planks[k][5] - 0.5, seed=r.random(), sprung=self.lift(k, t) * math.copysign(1.0, (C if deck else out) @ turn @ frame[2]), free=int(self.free[k]),
            stormy=stormy, crack=points[0 if self.free[k] < 0 else 2] @ turn + self.place,
        )

    def part_piece(self, name, speed):
        """A part of the cabin, the lid of the hatch or the bowsprit when it breaks."""
        part, t = PARTS[name], self.parts[name]
        r, turn, wind = np.random.default_rng(list(name.encode())), self.axes(t), float(speed[min(round(t * TICKS), len(speed) - 1)])
        a, b, c = part["center"]
        center = np.array([a, b, sheer(HALF) + 0.69 if c is None else c + sheer(a) - DECK_DROP])
        frame, size = framed(part["along"] @ turn, part["wide"] @ turn), np.array(part["size"])
        sprit, held = c is None, np.array([part["held"] @ part["along"], part["held"] @ part["wide"]])
        across = np.array([held[1], held[0]]) * 0.85
        pins = [(-size[0] * 0.98, 0.0)] if sprit else [tuple((held * 0.98 + sign * across) * size[:2]) for sign in (1, -1)]
        free = -(held[0] * size[0] * frame[0] + held[1] * size[1] * frame[1])
        return Piece(
            start=round((t + 1e-3) * TICKS), center=self.place + center @ turn, frame=frame, size=size, density=PINE * (0.785 if sprit else 1), bend=0.0, pins=pins, hold=r.uniform(0.7, 1.6), strength=30.0, opened=r.uniform(1.1, 1.8),
            kick=swing(frame, free, part["out"] @ turn, 0.7 + 0.06 * wind), push=0.18, gust=0.35 * (wind > 18), ends=[0.25 if sprit else 0.0, 0.0], grain=(3.1 * len(name), 0.7 * len(name)), kind=6 if sprit else 9 if name == "roof" else 1, opening=part["opening"],
            shade=0.0, seed=r.random(), stormy=wind > 18, crack=self.place + center @ turn,
        )

    def rib_piece(self, side, k, speed):
        """The top of a rib when it breaks off."""
        r, t, a = np.random.default_rng((77, side, k)), self.rib_times[side, k], (k - RIBS // 2) * RIB_GAP
        turn, wind, points = self.axes(t), float(speed[round(t * TICKS)]), []
        for u in (0.1, 0.5, 0.9):
            c = mix(self.rib_heights[side, k], WHOLE_RIB, u) * sheer(a)
            out = np.array([0.0, 1.0 if side else -1.0, -(self.read(0, a, c + 0.10) - self.read(0, a, c - 0.10)) / 0.20])
            points.append(self.on_hull(a, c, side) - out / np.linalg.norm(out) * (SHELL + 0.10))
        points = np.array(points)
        chord = np.linalg.norm(points[2] - points[0])
        frame = framed((points[2] - points[0]) @ turn, A @ turn)
        bend = float((points[1] - 0.5 * (points[0] + points[2])) @ turn @ frame[2]) / 0.64
        size, stormy = np.array([0.5 * chord / 0.8, 0.072, 0.11]), wind > 18
        out = A if stormy else (1 if side else -1) * B * r.choice((-1, 1))
        return Piece(
            start=round((t + 1e-3) * TICKS), center=self.place + points[1] @ turn - frame[2] * bend / 3, frame=frame, size=size, density=PINE, bend=bend, pins=[(-0.95 * size[0], -0.04), (-0.95 * size[0], 0.04)],
            hold=r.uniform(0.5, 2.2), strength=25.0, opened=r.uniform(1.1, 2.0), kick=swing(frame, size[0] * frame[0], out @ turn, 0.6 + 0.05 * wind), push=0.25, gust=0.3 * stormy, ends=[0.10, 0.05],
            grain=(points[1][2] + 3 * (k - RIBS // 2), 0.7 * (k - RIBS // 2)), kind=2, opening=0, shade=0.0, seed=r.random(), stormy=stormy, crack=self.place + points[0] @ turn,
        )

    def lift(self, k, t):
        """How far the free end of a plank that is about to break has come off; the ones that snap do not lift."""
        u = 1 - max(self.torn[k] - t, 0.0) / SHAKING
        if u <= 0 or self.stubs[k]:
            return 0.0
        return u * u * (0.11 + 0.06 * math.sin(t * 37 + k) + 0.04 * math.sin(t * 23 + 2 * k) if self.stormy[k] else 0.07 + 0.008 * math.sin(t * 11 + k))

    def state(self, t):
        """The numbers of an instant: how each plank is and how much of each rib stands."""
        planks, waiting = self.planks.copy(), self.torn - t
        sound = self.sound(t)
        planks[:, 2] = np.clip(sound + 0.10 * (planks[:, 5] - 0.5), 0, 1)
        planks[:, 5] = 0.2 + 0.8 * (1 - sound)
        gone = waiting <= 0
        kept = gone & (self.stubs != 0)
        planks[gone, 1] = planks[gone, 0] - 1
        first = np.where(self.stubs > 0, 0.0, 1 + self.stubs)
        planks[kept, 0], planks[kept, 1] = first[kept], first[kept] + np.abs(self.stubs[kept])
        planks[kept, 5] = 1.0
        for k in np.flatnonzero((waiting > 0) & (waiting < SHAKING)):
            planks[k, 4] = self.free[k] * (planks[k, 4] + self.lift(k, t))
        ribs = np.where(t >= self.rib_times, self.rib_heights, WHOLE_RIB)
        return np.concatenate((planks.ravel(), ribs.ravel())).astype(np.float32)

    def sound(self, t):
        """How new the wood looks."""
        return mix(SOUND, WORN, smoothstep(0.0, 0.9, self.damage_at(t)))

    def tip(self):
        """Point of the bowsprit where the stay of the mast is tied."""
        return np.array([HALF + 2.9, 0.0, sheer(HALF) + 0.85])

    def pose(self, t, sway=0.0, beat=0.0, wind=0.0, shiver=0.0, tied=None):
        """Numbers that the kernels need: where the ship is, how it is and what the wind does to its ropes.

        ``tied`` is where the bowsprit has taken the end of the stay, if it has broken.
        """
        flags = sum(value for name, value in FLAGS.items() if t < self.parts[name])
        whole, turn = t < self.parts["sprit"], self.axes(t, shiver)
        fore = (*(self.tip() if tied is None else turn @ (tied - self.place)), mix(0.75, 1.15, smoothstep(0.0, 1.2, t - self.parts["sprit"])))
        return np.array((*self.place, *turn.ravel(), self.sound(t), sway, beat, wind, flags, 1.0 if whole else 0.36, *fore), np.float32)

    def pouring(self, t, trickle):
        """Threads of sand that fall from the ship: where, how many grains of each hundred and how wide."""
        rows = []
        for k, (spot, width, temper) in enumerate(zip(self.spouts(t), self.widths, self.tempers)):
            pulse = 0.55 + 0.45 * math.sin(0.23 * t + 6.3 * temper) * math.sin(0.11 * t + 4.1 * temper + k)
            rows.append((*spot, min(1.0, trickle * mix(0.25, 1.0, pulse)), width, 0.0))
        return torch.tensor(rows, device=DEVICE, dtype=torch.float32)


def on_tick(t):
    """Moment just before the first sample of the curves after ``t``, at which something breaks."""
    return math.ceil(t * TICKS) / TICKS - 1e-4


def framed(along, wide):
    """Rows of the axes of a piece in the desert: along it, across it and through its thickness."""
    along = along / np.linalg.norm(along)
    wide = wide - along * (wide @ along)
    wide /= np.linalg.norm(wide)
    return np.array([along, wide, np.cross(along, wide)])


def swing(frame, free, out, rate):
    """Turn around its nails that pushes the free end of a piece out, along its own axes and in radians per second."""
    axis = np.cross(free, out)
    axis /= max(np.linalg.norm(axis), 1e-6)
    return rate * (axis @ frame[0]), rate * (axis @ frame[1])
