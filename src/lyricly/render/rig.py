"""The camera and whoever holds it: the hand, the gusts that push it, the drums that shake it and the thunder."""

import math

import numpy as np
import torch

from ..geometry import FOCAL, TICKS
from .core import DEVICE

OVERSCAN = 1.055
WORDS_DEPTH = 15.0


def wander(t, seed, slow, fast, count=6):
    """Smooth random motion between -1 and 1, made of waves between two frequencies."""
    r = np.random.default_rng(seed)
    pitch = np.geomspace(slow, fast, count) * r.uniform(0.9, 1.1, count)
    weight = (slow / pitch) ** 0.55
    return (weight[:, None] * np.sin(2 * math.pi * pitch[:, None] * t + r.uniform(0, 2 * math.pi, (count, 1)))).sum(0) / weight.sum() * 1.45


def thunder(t, strikes):
    """How much the ground trembles after every flash."""
    level = np.zeros_like(t)
    for start in strikes:
        u = np.maximum(t - start - 0.22, 0)
        level = np.maximum(level, (1 - np.exp(-u / 0.06)) * np.exp(-u / 0.75))
    return level


class Rig:
    """Position, turn and zoom of the camera at every sample of the curves.

    What is far away only follows its turns, while the ground, the words and what flies in the air also slide when it
    moves from its place. ``strikes`` are the seconds at which lightning falls.
    """

    def __init__(self, storm, gust, push, rhythm, strikes=()):
        t = np.arange(len(storm)) / TICKS
        kick, jolt = np.minimum(rhythm.kick[: len(t)], 1.2), np.minimum(rhythm.jolt[: len(t)], 1.2)
        calm, fury = np.minimum(storm, 1.2) ** 1.5, np.minimum(storm, 1.2) ** 3
        rumble = thunder(t, strikes) * fury
        hand, buffet, blow = 4 + 15 * calm, 8.5 * fury * gust, 5.5 * fury * jolt + 6.5 * rumble
        self.pan_x = hand * wander(t, 1, 0.07, 0.45) + buffet * wander(t, 2, 1.1, 3.2) + blow * wander(t, 3, 6.0, 11.0)
        self.pan_y = 0.75 * hand * wander(t, 4, 0.09, 0.50) + 0.8 * buffet * wander(t, 5, 1.3, 3.6) + blow * wander(t, 6, 6.5, 12.0)
        self.roll = np.radians((0.16 + 0.75 * calm) * wander(t, 7, 0.05, 0.33) + 0.42 * fury * gust * wander(t, 8, 0.8, 2.4) + 0.10 * blow / 6 * wander(t, 9, 5.0, 9.0))
        self.zoom = OVERSCAN * (1 + 0.115 * push) * (1 + 0.020 * fury * kick)
        self.x = (0.35 + 0.55 * calm) * wander(t, 10, 0.04, 0.16) + 0.05 * buffet / 8 * wander(t, 11, 1.0, 2.5)
        self.y = (0.06 + 0.14 * calm) * wander(t, 12, 0.05, 0.22) - 0.035 * fury * kick
        self.z = 3.4 * push + 0.25 * calm * wander(t, 13, 0.06, 0.25)
        self.held = False

    def hold(self, zoom, x=0.0, z=0.0):
        """Keep the camera still at a place and a zoom, and the words exactly where they were laid out."""
        for values, value in ((self.zoom, zoom), (self.x, x), (self.z, z), (self.y, 0), (self.pan_x, 0), (self.pan_y, 0), (self.roll, 0)):
            values[:] = value
        self.held = True

    def at(self, n, angle):
        """The numbers that the kernels need: the view of the scene and, after it, the view of the words."""
        zoom, roll, x, y, z = (float(values[n]) for values in (self.zoom, self.roll, self.x, self.y, self.z))
        pan_x, pan_y = float(self.pan_x[n]), float(self.pan_y[n])
        words = 1 + 0.45 * (zoom - 1), pan_x * 0.85 + x / WORDS_DEPTH * FOCAL * 0.5, pan_y * 0.85 - y / WORDS_DEPTH * FOCAL * 0.5
        if self.held:
            words = 1.0, 0.0, 0.0
        numbers = (zoom, math.cos(roll), math.sin(roll), pan_x, pan_y, angle, x, y, z, words[0], math.cos(0.8 * roll), math.sin(0.8 * roll), *words[1:])
        return torch.tensor(numbers, device=DEVICE, dtype=torch.float32)
