"""The ship: a sound hull at the beginning, which the wind and the storms take apart plank by plank until its bones."""

import math

import numpy as np
import torch

from ...easing import mix, smoothstep
from ...render.core import DEVICE
from .kernels import load
from .plan import (
    axes, DECK_DROP, DECK_PIECES, DECK_ROWS, DECK_WIDTH, DEPTH, HALF, HULL_BASE, HULL_COLUMNS, HULL_LEFT, HULL_RISE, HULL_ROWS, HULL_STEP, MAST_A, MAST_TOP, PIECES, PLACE, PLANK, RIBS, SIDES,
    STRAKES, STRIPS,
)

NEVER = 1e9
STEP = 0.5
UPRIGHT, SLUMPED = 8.0, 14.0
SOUND, WORN = 0.66, 0.03
LOST = 0.76
SNAP = 0.35
SHAKING = 2.2
FLIGHT = 4.5
SPLINTERS = 90
BURST = 1.1
FELLED = 1.52
CANVAS = 2.0
SPOUTS = ((-6.9, 0.98, 1.03), (-4.7, 0.99, 1.03), (-2.3, 0.80, 0.30), (0.4, 0.80, 0.15), (2.4, 0.99, 1.03), (5.0, 0.80, 0.40), (6.7, 0.99, 1.03), (7.9, 0.99, 1.03), (9.2, 0.99, 1.03), (10.5, 0.98, 1.03))
SAIL_FROM, SAIL_TO, SAIL_DEEP = (MAST_A - 2.45, -1.12, MAST_TOP - 1.32), (MAST_A + 2.30, 0.52, MAST_TOP - 1.04), 3.45
PARTS = {
    "hatch": (0.52, (-0.7, 0.0, 0.33), (1.1, 0.9, 0.04)),
    "roof": (0.30, (-8.7, 0.0, 1.55), (1.56, 1.42, 0.05)),
    "near wall": (0.46, (-8.7, -1.22, 0.75), (1.35, 0.72, 0.035)),
    "front wall": (0.60, (-7.38, 0.0, 0.75), (1.25, 0.72, 0.035)),
    "far walls": (0.74, (-8.7, 1.22, 0.75), (1.35, 0.72, 0.035)),
    "sprit": (0.68, (HALF + 1.2, 0.0, DEPTH * 1.26 + 0.6), (1.9, 0.10, 0.10)),
    "pennant": (0.80, (MAST_A + 1.0, 0.0, MAST_TOP - 0.1), (0.9, 0.14, 0.01)),
}
FLAGS = {"near wall": 1, "front wall": 2, "far walls": 4, "roof": 8, "hatch": 16}
MAST_FALLS = 0.56


def sheer(a):
    """Height of the bulwark, as in ``ship.cu``."""
    s = a / HALF
    return DEPTH * (1 + 0.17 * s * s + 0.09 * s)


class Ship:
    """The state of every part of the ship along the song.

    ``damage_at`` is a function that says how much of what will be lost has already been lost at an instant, from 0 to
    1, and ``bury`` one that gives, for some points, the height of the sand at every ``STEP`` seconds. What the storms
    tear off flies away. In the calmer sections some planks only fall, and stay on the sand until it covers them.
    """

    def __init__(self, loft, bury, timeline, damage_at, rhythm):
        hull = torch.empty(4, HULL_ROWS, HULL_COLUMNS, device=DEVICE)
        loft(HULL_ROWS, HULL_COLUMNS, hull, HULL_ROWS, HULL_COLUMNS)
        self.hull, self.table = hull, hull.cpu().numpy()
        self.place, self.random = np.array(PLACE), np.random.default_rng(31)
        self.damage_at, self.duration = damage_at, timeline.duration
        self.lay_planks()
        self.schedule(bury, timeline, rhythm)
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
        return np.array([self.land(self.on_hull(a, height * sheer(a), 0, out), t) for a, height, out in SPOUTS])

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
        self.torn, self.flies, self.stubs = np.full(count, NEVER), np.ones(count, bool), np.zeros(count)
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
            options = [k for k in range(count) if self.afloat[k] and self.torn[k] == NEVER and self.appeal(k) > -1 and (cover[step, k] < -0.06).any()]
            if not options:
                break
            chosen = max(options, key=lambda k: self.appeal(k) + stormy * self.exposure(k) + 1.0 * r.random() + 0.26 * sum(self.torn[other] < NEVER for other in self.neighbors(k)))
            self.torn[chosen] = t
            self.flies[chosen] = stormy or (name == "NORMAL" and r.random() < 0.40)
            self.stubs[chosen] = r.uniform(0.12, 0.42) * (1 if r.random() < 0.5 else -1) if r.random() < SNAP else 0.0
        self.parts = {name: rhythm.strongest(self.when(share), 0.5) for name, (share, _, _) in PARTS.items()}
        self.felled = rhythm.strongest(self.when(MAST_FALLS), 0.8)
        self.rags = np.sort([self.when(share) for share in np.linspace(0.10, 0.90, STRIPS)])[r.permutation(STRIPS)]
        self.rag_lengths = np.where(r.random(STRIPS) < 0.25, 0.0, r.uniform(0.10, 0.62, STRIPS))
        self.rib_times = np.where(r.random((SIDES, RIBS)) < 0.34, [[self.when(share) for share in row] for row in r.uniform(0.45, 1.0, (SIDES, RIBS))], NEVER)
        self.rib_heights = r.uniform(0.45, 0.80, (SIDES, RIBS))
        self.drop(bury)

    def appeal(self, k):
        """How easily a plank breaks: first the ones that are seen; the lowest ones, never."""
        part, row, _ = self.keys[k]
        if part == SIDES:
            return 0.20
        if part == 0:
            return -2.0 if row < 4 else 0.22 if row < STRAKES - 2 else 0.05
        return -2.0 if row < 7 else 0.10

    def exposure(self, k):
        """How much a storm prefers a plank: those of the stern, where the wind strikes first."""
        return 0.30 * (self.keys[k][0] == 0) - 0.040 * self.spots[k][1][0]

    def drop(self, bury):
        """Find the place where every plank that does not fly away comes to rest, and the height of the sand there."""
        r, self.falling = self.random, [k for k in np.argsort(self.torn) if self.torn[k] < NEVER and not self.flies[k]]
        self.rests, self.flat, self.time_down = {}, {}, {}
        for k in self.falling:
            x, _, z = self.land(self.spots[k][1], self.torn[k])
            away = r.uniform(33.5, 38.0) if self.keys[k][0] == 1 else r.uniform(13.0, 19.8)
            turn, tilt = r.uniform(-0.9, 0.9), r.uniform(-0.10, 0.10)
            along = np.array([math.cos(turn) * math.cos(tilt), math.sin(tilt), math.sin(turn) * math.cos(tilt)])
            up = np.array([r.uniform(-0.12, 0.12), 1.0, r.uniform(-0.12, 0.12)])
            up -= along * (up @ along)
            up /= np.linalg.norm(up)
            self.rests[k] = np.array([x + r.uniform(0.8, 6.0), 0.0, mix(z, away, r.uniform(0.7, 1.0))])
            self.flat[k], self.time_down[k] = np.array([along, np.cross(up, along), up]), r.uniform(1.0, 1.5)
        if self.falling:
            self.sand = bury(np.stack([self.rests[k] for k in self.falling]))
            for n, k in enumerate(self.falling):
                first = min(math.ceil((self.torn[k] + self.time_down[k]) / STEP), len(self.sand) - 1)
                self.rests[k][1] = self.sand[first, n]

    def state(self, t):
        """The numbers of an instant: the planks, how much of each rib stands and how much of the sail hangs."""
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
            u = 1 - waiting[k] / SHAKING
            planks[k, 4] += u * u * (0.13 + 0.07 * math.sin(t * 37 + k) + 0.05 * math.sin(t * 23 + 2 * k))
        ribs = np.where(t >= self.rib_times, self.rib_heights, 0.97)
        sail = np.where(t >= self.rags, self.rag_lengths, 1.0)
        return torch.from_numpy(np.concatenate((planks.ravel(), ribs.ravel(), sail)).astype(np.float32)).to(DEVICE)

    def sound(self, t):
        """How new the wood looks."""
        return mix(SOUND, WORN, smoothstep(0.0, 0.9, self.damage_at(t)))

    def flight(self, k, t, center, frame, size, tone, speed, luck):
        """Something that the wind takes away, ``t`` seconds after it breaks loose."""
        away = speed * (0.42 + 0.22 * luck) * (t - 0.80 * (1 - math.exp(-t / 0.80)))
        rise = (1.7 + 2.2 * luck) * t * t / (0.35 + t) + 0.22 * math.sin(5.1 * t + 6 * luck) * min(t, 1.0)
        center = center + np.array([away, rise, -2.6 * (t - 0.3 * (1 - math.exp(-t / 0.3)))])
        spin = np.array([0.35 + 0.3 * luck, 0.55 - luck, 1.0])
        return np.concatenate((center, (frame @ rotation(spin / np.linalg.norm(spin), -(1.8 + 1.4 * luck) * t * t / (0.5 + t))).ravel(), size, [tone]))

    def loose(self, t, speed):
        """Everything that is flying, falling or lying on the sand: position, axes, half of the sizes and tone."""
        pieces, tone, wind = [], self.sound(t), max(speed, 9.0)
        for k in np.flatnonzero((t >= self.torn) & (t < np.where(self.flies, self.torn + FLIGHT, NEVER))):
            u, luck, turn = t - self.torn[k], (self.torn[k] * 3.7 + 0.31 * k) % 1, self.axes(self.torn[k])
            size, center = self.sizes[k].copy(), self.spots[k][1].copy()
            if self.stubs[k]:
                size[0] *= 1 - abs(self.stubs[k])
                center += self.frames[k][0] * 0.5 * PLANK * self.stubs[k]
            center, frame = self.place + center @ turn, self.frames[k] @ turn
            if self.flies[k]:
                pieces.append(self.flight(k, u, center, frame, size, tone, wind, luck))
                continue
            rest, flat, down = self.rests[k], self.flat[k], self.time_down[k]
            s = min(u / down, 1.0)
            after = max(u - down, 0.0)
            ground = self.lowest(k, t)
            target = np.array([rest[0], (ground if after else rest[1]) + size[2] + 0.02, rest[2]])
            place = center + (target - center) * np.array([s, 0, s])
            place[1] = mix(center[1], target[1], s * s) + (0.5 + 1.1 * luck) * 4 * s * (1 - s) * (1 - 0.4 * s) + 0.10 * math.exp(-5 * after) * abs(math.sin(11 * after)) * (after > 0)
            place[0] += 0.45 * (1 - math.exp(-3 * after))
            if after and self.height_now(k, t) > place[1] + 0.30:
                continue
            eased = s * s * (3 - 2 * s)
            blend = orthogonal(mix(frame, flat, eased)) @ rotation(np.array([0.0, 0.0, 1.0]), -2 * math.pi * (1 + int(luck > 0.6)) * eased)
            pieces.append(np.concatenate((place, blend.ravel(), size, [tone])))
        for name, (_, center, size) in PARTS.items():
            u = t - self.parts[name]
            if 0 <= u < FLIGHT:
                a, b, c = center
                lift = 0.0 if name in ("sprit", "pennant") else sheer(a) - DECK_DROP
                turn = self.axes(self.parts[name])
                own = np.eye(3) if name in ("roof", "hatch", "sprit", "pennant") else np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) if "wall" in name and name != "front wall" else np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
                pieces.append(self.flight(0, u, self.place + np.array([a, b, c + lift]) @ turn, own @ turn, size, CANVAS if name == "pennant" else tone, wind, (self.parts[name] * 1.7) % 1))
        for n in np.flatnonzero((t >= self.rags) & (t < self.rags + FLIGHT)):
            along, length = (n + 0.5) / STRIPS, 1 - self.rag_lengths[n]
            center = mix(np.array(SAIL_FROM), np.array(SAIL_TO), along) - np.array([-0.1, 0.35, (self.rag_lengths[n] + length / 2) * SAIL_DEEP])
            turn, u = self.axes(self.rags[n]), t - self.rags[n]
            size = (0.27, min(0.5 * length * SAIL_DEEP, 0.75) * (0.80 + 0.20 * math.cos(9 * u)), 0.012)
            pieces.append(self.flight(n, u, self.place + center @ turn, np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) @ turn, size, CANVAS, 1.15 * wind, (0.37 * n) % 1))
        table = np.array(pieces, np.float32).reshape(-1, 16) if pieces else np.zeros((1, 16), np.float32)
        return torch.from_numpy(table).to(DEVICE), len(pieces)

    def lowest(self, k, t):
        """Lowest that the sand has been under a fallen plank, which sinks with it but is never raised."""
        n = self.falling.index(k)
        first, last = min(math.ceil((self.torn[k] + self.time_down[k]) / STEP), len(self.sand) - 1), min(t / STEP, len(self.sand) - 1)
        heights = self.sand[first : int(last) + 1, n]
        return min(float(heights.min()) if len(heights) else float(self.sand[first, n]), self.height_now(k, t)) if last > first else float(self.sand[first, n])

    def height_now(self, k, t):
        n, last = self.falling.index(k), min(t / STEP, len(self.sand) - 1)
        low = int(last)
        return float(mix(self.sand[low, n], self.sand[min(low + 1, len(self.sand) - 1), n], last - low))

    def breaks(self, t):
        """Where something has just broken: the splinters that jump, their age and the seed of each break."""
        rows = []
        for k in np.flatnonzero((t >= self.torn) & (t < self.torn + BURST)):
            rows.append((*self.land(self.spots[k][1] + self.frames[k][0] * 0.4 * PLANK * (1 if self.stubs[k] >= 0 else -1), self.torn[k]), t - self.torn[k], float(k), 1.0))
        for at, point in [(self.parts[name], (a, b, c + sheer(a) - DECK_DROP)) for name, (_, (a, b, c), _) in PARTS.items() if name not in ("sprit", "pennant")] + [(self.felled, (-5.3, 0.0, 3.6))]:
            if 0 <= t - at < BURST:
                rows.append((*self.land(point, at), t - at, at % 97, 2.2))
        table = np.array(rows, np.float32).reshape(-1, 6) if rows else np.zeros((1, 6), np.float32)
        return torch.from_numpy(table).to(DEVICE), len(rows)

    def pose(self, t, sway, beat, wind, shiver):
        """Numbers that the kernels need: where the ship is, how it is and what the wind does to its cloth and ropes."""
        whole = {name: t < at for name, at in self.parts.items()}
        flags = sum(value for name, value in FLAGS.items() if whole[name])
        u = max(t - self.felled, 0.0)
        fall = min(u / 1.35, 1.0)
        fallen = FELLED * (fall**2.4 - 0.035 * math.exp(-4 * max(u - 1.35, 0)) * abs(math.sin(8 * max(u - 1.35, 0)))) if u else 0.0
        torn = float(np.mean(t >= self.rags))
        stream = 0.35 + 0.65 * min(wind, 1.0)
        fore = (HALF + 2.9, 0.0, sheer(HALF) + 0.85, 0.75) if whole["sprit"] else (MAST_A + 3.4 * stream, -0.7 + 0.5 * sway, MAST_TOP - 0.55 - 4.2 * (1.15 - 0.55 * stream), 0.35)
        whip = smoothstep(0.0, 1.0, u)
        back = (-5.35, 0.0, 7.55, 1.05) if not u else (mix(-5.35, MAST_A + 1.6 * stream, whip), -0.45 * whip + 0.3 * sway, mix(7.55, MAST_TOP - 5.4, whip), 0.3)
        if u and back[0] > MAST_A - 0.7:
            back = (max(back[0], MAST_A + 0.25), *back[1:])
        sound = self.sound(t)
        numbers = (*self.place, *self.axes(t, shiver).ravel(), sound, sound, sway, beat, wind, 0.95 * whole["pennant"], torn, flags, fallen, *fore, 1.0 if whole["sprit"] else 0.36, *back)
        return torch.tensor(numbers, device=DEVICE, dtype=torch.float32)

    def pouring(self, t, trickle):
        """Threads of sand that fall from the ship: where, how many grains of each hundred and how wide."""
        rows = []
        for k, (spot, width, temper) in enumerate(zip(self.spouts(t), self.widths, self.tempers)):
            pulse = 0.55 + 0.45 * math.sin(0.23 * t + 6.3 * temper) * math.sin(0.11 * t + 4.1 * temper + k)
            rows.append((*spot, min(1.0, trickle * mix(0.25, 1.0, pulse)), width, 0.0))
        return torch.tensor(rows, device=DEVICE, dtype=torch.float32)


def rotation(axis, angle):
    """Matrix that turns row vectors around an axis."""
    x, y, z = axis
    cross = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def orthogonal(frame):
    """Closest rotation to a mix of two of them."""
    first = frame[0] / max(np.linalg.norm(frame[0]), 1e-6)
    second = frame[1] - first * (frame[1] @ first)
    second /= max(np.linalg.norm(second), 1e-6)
    return np.array([first, second, np.cross(first, second)])
