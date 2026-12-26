"""What comes loose from the ship, moved by its weight, the wind, its last nails and everything that it hits."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from ...geometry import TICKS
from ...render.core import DEVICE
from .kernels import load

CHUNK = 6
SUBSTEPS = 8
STATES, VALUES, SAMPLE, BLOWS = 64, 35, 8, 8
SPLASH = 1.7
RECOIL = 0.09
SHAKEN, KEPT = 1.1, 0.30
CAPPED = 4
LOOSE = 33
COVERED = -0.12
CRACK = 1.1


@dataclass
class Piece:
    """A piece of wood when it breaks, at the sample ``start`` of the curves.

    ``frame`` has its axes in the desert and ``size`` the half of its measures. It hangs from its ``pins`` until
    ``hold`` seconds have passed, it has turned ``opened`` radians or they bear ``strength`` times its weight.
    ``kick`` is how fast it opens around them during its first ``push`` seconds, and ``gust`` how much harder the wind
    blows on it at that moment. ``ends`` says how ragged its ends are, and ``grain`` where it is in the drawing of the
    wood. Its end ``free``, 1 or -1, was bent ``sprung`` metres, and straightens at once.
    """

    start: int
    center: np.ndarray
    frame: np.ndarray
    size: np.ndarray
    density: float
    bend: float
    pins: list
    hold: float
    strength: float
    opened: float
    kick: tuple
    push: float
    gust: float
    ends: list
    grain: tuple
    kind: int
    opening: int
    shade: float
    seed: float
    stormy: bool
    crack: np.ndarray
    sprung: float = 0.0
    free: int = 1

    def numbers(self):
        """The values that the simulation needs, in the order of ``Body`` in ``debris.cu``."""
        first, second = self.pins[0], self.pins[-1]
        mass = 8 * float(np.prod(self.size)) * self.density
        return (self.start, *self.center, *self.frame.ravel(), *self.size, mass, self.bend, len(self.pins), *first, *second, self.hold, self.strength, *self.kick, self.push, self.seed, *quaternion(self.frame), self.gust, self.opened)


class Debris:
    """Where every loose piece is at each sample of the curves, simulated once when the scene is created.

    ``winds`` has the speed of the wind at every sample, and ``grounds`` is a function that gives the numbers that shape
    the sand at one of them.
    """

    def __init__(self, ship, winds, grounds, ticks):
        self.pieces = sorted(ship.pieces, key=lambda piece: piece.start)
        self.sound = ship.sound
        count, chunks = len(self.pieces), math.ceil(ticks / CHUNK)
        poses = np.stack([ship.pose(k * CHUNK / TICKS) for k in range(chunks + 1)])
        planks = np.stack([ship.state((k + 1) * CHUNK / TICKS) for k in range(chunks)])
        sands = np.array([grounds(min(k * CHUNK, ticks - 1)) for k in range(chunks + 1)], np.float32)
        poses, planks, sands, bodies = (torch.from_numpy(np.asarray(table, np.float32)).to(DEVICE) for table in (poses, planks, sands, [piece.numbers() for piece in self.pieces]))
        winds = torch.from_numpy(np.pad(winds, (0, CHUNK + 1), mode="edge").astype(np.float32)).to(DEVICE)
        states, blows = torch.zeros(count, STATES, device=DEVICE), torch.zeros(count, BLOWS, 8, device=DEVICE)
        samples = torch.zeros(chunks * CHUNK, count, SAMPLE, device=DEVICE)
        (tumble,) = load("debris", "tumble", STATES=STATES, VALUES=VALUES, SAMPLE=SAMPLE, BLOWS=BLOWS, SUBSTEPS=SUBSTEPS, AFLOAT=poses.shape[1], GROUND=sands.shape[1])
        for k in range(self.pieces[0].start // CHUNK if count else chunks, chunks):
            tumble.spread(
                count, states, samples[k * CHUNK :], blows, states.clone(), bodies, winds, ship.hull, planks[k], poses[k], poses[k + 1], sands[k], sands[k + 1], count, k * CHUNK, CHUNK,
            )
        self.samples, blows, states = samples.cpu().numpy(), blows.cpu().numpy(), states.cpu().numpy()
        self.starts = np.array([piece.start for piece in self.pieces])
        self.sizes, self.ends, self.grains = (np.array([getattr(piece, name) for piece in self.pieces]) for name in ("size", "ends", "grain"))
        self.bends, self.kinds, self.openings, self.shades, self.seeds = (np.array([getattr(piece, name) for piece in self.pieces], np.float64) for name in ("bend", "kind", "opening", "shade", "seed"))
        self.sprung, self.free = (np.array([getattr(piece, name) for piece in self.pieces], np.float64) for name in ("sprung", "free"))
        self.sprit = next(k for k, piece in enumerate(self.pieces) if piece.kind == 6)
        self.stay = (ship.land(ship.tip(), self.starts[self.sprit] / TICKS) - self.pieces[self.sprit].center) @ self.pieces[self.sprit].frame.T
        self.blows = blows[blows[..., 0] > 0]
        self.cracks = [(piece.start / TICKS, *piece.crack, 2.2 if 0 < piece.opening < CAPPED else 1.0 if piece.stormy else 0.45) for piece in self.pieces]
        self.cracks += [(float(state[18]), *map(float, state[58:61]), 0.8 if piece.stormy else 0.35) for piece, state in zip(self.pieces, states) if state[18] > 0]

    def loose(self, n, t):
        """The pieces that are not buried nor out of sight: how each one is, as ``loose.cu`` reads it, and how many."""
        n = min(n, len(self.samples) - 1)
        now = self.samples[n]
        shown = np.flatnonzero((self.starts <= n) & (now[:, 7] > COVERED) & (np.abs(now[:, 0]) < 1.05 * (now[:, 2] + 8) + 9) & (now[:, 2] > -2))
        if not len(shown):
            return torch.zeros(1, LOOSE, device=DEVICE), 0
        now, first, last = now[shown], np.maximum(n - 1, self.starts[shown]), min(n + 1, len(self.samples) - 1)
        before, after, span = self.samples[first, shown], self.samples[last, shown], ((last - first) / TICKS)[:, None]
        speed, spin = (after[:, :3] - before[:, :3]) / np.maximum(span, 1e-3), turning(before[:, 3:7], after[:, 3:7]) / np.maximum(span, 1e-3)
        age = (n - self.starts[shown]) / TICKS
        tones = np.clip(self.sound(t) + 0.10 * self.shades[shown], 0, 1)
        table = np.column_stack((
            now[:, :3], rows(now[:, 3:7]), self.sizes[shown], tones, self.bends[shown], self.ends[shown], self.grains[shown], self.kinds[shown], self.openings[shown], speed[:, 0], 40 * self.seeds[shown], speed[:, 1:], spin,
            self.sprung[shown] * np.exp(-age / RECOIL), self.free[shown], KEPT + (1 - KEPT) * np.exp(-age / SHAKEN),
        ))
        return torch.from_numpy(table.astype(np.float32)).to(DEVICE), len(shown)

    def bowsprit(self, n):
        """Where the end of the stay is tied to the bowsprit once it has broken, or ``None`` while it stands."""
        if n < self.starts[self.sprit]:
            return None
        now = self.samples[min(n, len(self.samples) - 1), self.sprit]
        return now[:3] + self.stay @ rows(now[None, 3:7]).reshape(3, 3)

    def breaks(self, t):
        """Where wood has just cracked: the splinters that jump, their age, the seed of each crack and its strength."""
        found = [(x, y, z, t - at, float(k), power) for k, (at, x, y, z, power) in enumerate(self.cracks) if 0 <= t - at < CRACK]
        return torch.tensor(found or [(0.0,) * 6], device=DEVICE, dtype=torch.float32), len(found)

    def splashes(self, t):
        """Where something has just hit the sand and throws it up: place, age, speed of the blow, seed and movement."""
        found = [(*blow[1:4], t - blow[0], blow[4] * min(blow[7] / 60, 1.4), 1000 * blow[0] % 997, *blow[5:7]) for blow in self.blows if 0 <= t - blow[0] < SPLASH]
        return torch.tensor(np.array(found or [(0.0,) * 8], np.float32), device=DEVICE), len(found)


def quaternion(frame):
    """Turn that takes the axes of the desert to the rows of ``frame``."""
    m = frame.T
    q = np.array([1 + m[0, 0] + m[1, 1] + m[2, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2]])
    k = int(np.argmax(q))
    a, b, c = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    d, e, f = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
    q = np.array(((q[0], a, b, c), (a, q[1], d, e), (b, d, q[2], f), (c, e, f, q[3]))[k])
    return q / np.linalg.norm(q)


def rows(q):
    """Axes of the pieces, one after another, from their turns."""
    w, x, y, z = q.T
    return np.column_stack((
        1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y), 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x), 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
    ))


def turning(before, after):
    """Turn between two positions as a vector: its direction is the axis and its length the angle."""
    after = after * np.sign((before * after).sum(1, keepdims=True) + 1e-12)
    w0, v0, w1, v1 = before[:, :1], before[:, 1:], after[:, :1], after[:, 1:]
    v = w0 * v1 - w1 * v0 - np.cross(v1, v0)
    return 2 * v
