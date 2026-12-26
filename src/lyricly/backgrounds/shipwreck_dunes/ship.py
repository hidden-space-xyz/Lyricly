"""The ship: the state of every plank along the song, the ones that the storm tears off and the sand that pours out."""

import math

import numpy as np
import torch

from ...easing import mix, smoothstep
from ...render.core import DEVICE
from .kernels import load
from .plan import axes, DEPTH, HALF, HULL_BASE, HULL_COLUMNS, HULL_LEFT, HULL_RISE, HULL_ROWS, HULL_STEP, PIECES, PLACE, PLANK, SIDES, STRAKES

NEVER = 1e9
STEP = 0.5
DEEP = 0.12
STRIPS = 5.2
FIRST_STRIP = 3.0
FLIGHT = 4.0
SHAKING = 1.6
SPOUTS = ((-6.9, 0.92, 0.10), (-4.7, 0.94, 0.30), (-2.3, 0.95, -0.30), (0.4, 0.95, 0.15), (2.4, 0.96, -0.45), (5.0, 0.95, 0.40), (6.7, 0.97, 1.02), (7.9, 0.88, 1.02), (9.2, 0.96, 1.02), (10.5, 0.93, 1.02))


def sheer(a):
    """Height of the deck, as in ``ship.cu``."""
    s = a / HALF
    return DEPTH * (1 + 0.17 * s * s + 0.09 * s)


class Ship:
    """A wreck whose planks change one by one while the sand hides them, until none of the first ones is left.

    ``bury`` is a function that gives, for some points, the height of the sand at every ``STEP`` seconds.
    """

    def __init__(self, loft, bury, timeline, crest_at, rhythm):
        hull = torch.empty(4, HULL_ROWS, HULL_COLUMNS, device=DEVICE)
        loft(HULL_ROWS, HULL_COLUMNS, hull, HULL_ROWS, HULL_COLUMNS)
        self.hull, self.table = hull, hull.cpu().numpy()
        self.axes, self.place = np.array(axes()), np.array(PLACE)
        self.random = np.random.default_rng(31)
        self.lay_planks()
        self.schedule(bury, timeline, rhythm)
        self.crest_at = crest_at
        self.spouts = np.array([self.land(self.on_hull(a, height * sheer(a), 0, out)) for a, height, out in SPOUTS])
        self.widths = 0.03 + 0.07 * self.random.random(len(SPOUTS))
        self.tempers = self.random.random(len(SPOUTS))

    def land(self, point):
        """Turn a point of the ship into one of the desert."""
        return self.place + point @ self.axes

    def read(self, plane, a, c):
        column = min(max(round((a - HULL_LEFT) / HULL_STEP - 0.5), 0), HULL_COLUMNS - 1)
        row = min(max(round((c - HULL_BASE) / HULL_RISE - 0.5), 0), HULL_ROWS - 1)
        return float(self.table[plane, row, column])

    def on_hull(self, a, c, side, out=1.0):
        """Point of the side of the ship at the height ``c``; ``out`` is its distance to the keel as a fraction."""
        return np.array([a, (1 if side else -1) * out * max(self.read(0, a, c), 0.05), c])

    def lay_planks(self):
        """Decide which planks the wreck has from the start, and where each one is."""
        r = self.random
        shape = (SIDES, STRAKES, PIECES)
        self.planks = np.zeros((*shape, 6), np.float32)
        self.spots, self.frames = np.zeros((*shape, 3, 3)), np.zeros((*shape, 3, 3))
        self.sizes = np.zeros((*shape, 3))
        self.afloat = np.zeros(shape, bool)
        for side, strake, piece in np.ndindex(shape):
            start = (piece - (0.38 * strake) % 1) * PLANK - HALF
            middle = start + PLANK / 2
            hole = math.exp(-(((middle + 1.2) / 4.4) ** 2) - ((strake - 9.0) / 1.7) ** 2) + 0.7 * math.exp(-(((middle - 6.8) / 2.2) ** 2) - ((strake - 8.2) / 1.2) ** 2)
            whole = r.random() > (0.02 if strake < 5 else 0.10 if strake >= STRAKES - 2 else 0.12 + 0.95 * hole)
            first, last = 0.0, 1.0
            if strake >= 5 and r.random() < 0.20 + 0.45 * hole:
                first, last = ((0.0, r.uniform(0.35, 0.8)), (r.uniform(0.2, 0.65), 1.0))[r.integers(2)]
            self.planks[side, strake, piece] = (first, last if whole else first - 1, 0, 0.012 * r.random(), 0.05 * r.random() ** 2, 0.5 + 0.5 * r.random())
            self.afloat[side, strake, piece] = abs(middle) < HALF - 1.0
            points = [self.at_strake(min(max(start + u * PLANK, -HALF * 0.97), HALF * 0.97), strake, side) for u in (0.1, 0.5, 0.9)]
            self.spots[side, strake, piece] = [self.land(point) for point in points]
            along = points[2] - points[0]
            along /= max(np.linalg.norm(along), 1e-6)
            wide = self.at_strake(min(max(middle, -HALF * 0.97), HALF * 0.97), strake + 0.3, side) - self.at_strake(min(max(middle, -HALF * 0.97), HALF * 0.97), strake - 0.3, side)
            wide -= along * (wide @ along)
            wide /= max(np.linalg.norm(wide), 1e-6)
            self.frames[side, strake, piece] = np.array([along, wide, np.cross(along, wide)]) @ self.axes
            self.sizes[side, strake, piece] = (PLANK / 2, 0.5 * self.read(3, middle, DEPTH) / STRAKES, 0.036)

    def at_strake(self, a, strake, side):
        column = min(max(round((a - HULL_LEFT) / HULL_STEP - 0.5), 0), HULL_COLUMNS - 1)
        c = HULL_BASE + (int(np.searchsorted(self.table[2, :, column], min((strake + 0.5) / STRAKES, 0.995))) + 0.5) * HULL_RISE
        return self.on_hull(a, min(c, sheer(a)), side)

    def schedule(self, bury, timeline, rhythm):
        """Choose when the storm tears each plank off and when, while the sand covers it, a new one takes its place."""
        r, shape = self.random, (SIDES, STRAKES, PIECES)
        cover = bury(self.spots.reshape(-1, 3)).reshape(-1, *shape, 3) - self.spots[None, ..., 1]
        hidden, bare = (cover > DEEP).all(-1), (cover < -0.10).all(-1)
        self.torn, self.renewed = np.full(shape, NEVER), np.full(shape, NEVER)
        for name, start, end in timeline.spans:
            t = start + FIRST_STRIP
            while name in ("INTENSE", "VERY INTENSE") and t < end - 0.5:
                self.strip(rhythm.strongest(t, 0.6), bare)
                t += STRIPS if name == "INTENSE" else 0.6 * STRIPS
        for spot in np.ndindex(shape):
            times = np.flatnonzero(hidden[(slice(None), *spot)]) * STEP
            if self.torn[spot] < NEVER:
                times = times[times > self.torn[spot] + FLIGHT]
            if len(times):
                stretches = np.split(times, np.flatnonzero(np.diff(times) > 1.5 * STEP) + 1)
                chosen = stretches[0 if self.torn[spot] < NEVER else r.integers(len(stretches))]
                self.renewed[spot] = chosen[len(chosen) // 2]

    def strip(self, t, bare):
        """Tear off, at ``t`` seconds, one of the planks that the sand leaves in sight."""
        r, k = self.random, min(round(t / STEP), len(bare) - 1)
        best, chosen = -math.inf, None
        for strake, piece in np.ndindex(STRAKES, PIECES):
            first, last = self.planks[0, strake, piece, :2]
            if self.torn[0, strake, piece] == NEVER and bare[k, 0, strake, piece] and self.afloat[0, strake, piece] and last - first > 0.75:
                score = r.random() + (0.4 if 6 <= strake <= 10 else 0.0) - 0.07 * self.spots[0, strake, piece, 1, 0]
                if score > best:
                    best, chosen = score, (0, strake, piece)
        if chosen:
            self.torn[chosen] = t

    def state(self, t):
        """Planks of an instant: where they start and end, how new, raised, sprung and worn they are."""
        planks = self.planks.copy()
        planks[..., 2] = t >= self.renewed
        gone = (t >= self.torn) & (t < self.renewed)
        planks[gone, 1] = planks[gone, 0] - 1
        waiting = self.torn - t
        for spot in np.argwhere((waiting > 0) & (waiting < SHAKING)):
            u = 1 - waiting[tuple(spot)] / SHAKING
            planks[(*spot, 4)] += u * u * (0.16 + 0.07 * math.sin(t * 37) + 0.05 * math.sin(t * 23))
        planks[..., 5] *= np.where(planks[..., 2] > 0, 0.25, 1.0)
        planks[..., 4] *= np.where(planks[..., 2] > 0, 0.3, 1.0)
        return torch.from_numpy(planks.reshape(-1, 6)).to(DEVICE)

    def loose(self, t, speed):
        """Planks that fly away: position, axes, half of their sizes and tone."""
        flying = []
        for spot in np.argwhere((t >= self.torn) & (t < self.torn + FLIGHT)):
            spot = tuple(spot)
            u, luck = t - self.torn[spot], (self.torn[spot] * 3.7) % 1
            away = speed * 0.55 * (u - 0.85 * (1 - math.exp(-u / 0.85)))
            frame = self.frames[spot]
            center = self.spots[spot][1] + np.array([away, (1.5 + 0.9 * luck) * u * u / (0.35 + u) + 0.22 * math.sin(5.1 * u + 6 * luck) * min(u, 1.0), -2.6 * (u - 0.3 * (1 - math.exp(-u / 0.3)))])
            spin = np.array([0.35 + 0.3 * luck, 0.55 - luck, 1.0])
            flying.append(np.concatenate((center, (frame @ rotation(spin / np.linalg.norm(spin), -2.4 * u * u / (0.5 + u))).ravel(), self.sizes[spot], [0.0])))
        table = np.array(flying, np.float32).reshape(-1, 16) if flying else np.zeros((1, 16), np.float32)
        return torch.from_numpy(table).to(DEVICE), len(flying)

    def pose(self, t, sway):
        """Numbers that the kernels need to place the ship, with how new its timbers and its mast are."""
        crest = self.crest_at(t)
        numbers = (*self.place, *self.axes.ravel(), smoothstep(11.0, 16.0, crest), smoothstep(-2.0, 16.5, crest), sway)
        return torch.tensor(numbers, device=DEVICE, dtype=torch.float32)

    def pouring(self, t, trickle, drain):
        """Threads of sand that fall from the ship: where, how many grains of each hundred and how wide."""
        rows = []
        for k, (spot, width, temper) in enumerate(zip(self.spouts, self.widths, self.tempers)):
            pulse = 0.55 + 0.45 * math.sin(0.23 * t + 6.3 * temper) * math.sin(0.11 * t + 4.1 * temper + k)
            rows.append((*spot, min(1.0, trickle * mix(0.25, 1.0, pulse) + drain), width * (1 + 1.2 * drain), 0.0))
        return torch.tensor(rows, device=DEVICE, dtype=torch.float32)


def rotation(axis, angle):
    """Matrix that turns row vectors around an axis."""
    x, y, z = axis
    cross = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
