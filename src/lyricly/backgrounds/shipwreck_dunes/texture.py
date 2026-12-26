"""The grain of the sand: the ripples that the wind leaves on it, which are simulated, and the speckle of its grains."""

import torch
import torch.nn.functional as F

from ...render.core import DEVICE, gaussian_blur

RIPPLES = 2048
STEPS = 900
HOP, GAIN = 5.0, 2.4
CARRIED, SHELTERED = 0.08, 0.7
CREEP_ALONG, CREEP_ACROSS = 0.08, 0.20
GRAINS = 1024


def shift(h, along, across=0):
    return torch.roll(h, (across, along), (0, 1))


def ripples():
    """A tile of sand whose ripples have grown out of nothing.

    In every step the wind lifts some sand from each point, less from the sides that are sheltered from it, and drops it
    further on, the further the higher it was. The grains that they hit creep around. That is enough for the sand to
    gather in ripples that join and split, with a gentle side towards the wind and a steep one behind.
    """
    g = torch.Generator().manual_seed(5)
    h = (0.02 * torch.randn(RIPPLES, RIPPLES, generator=g)).to(DEVICE)
    g = torch.Generator(DEVICE).manual_seed(6)
    column = torch.arange(RIPPLES, device=DEVICE).expand(RIPPLES, RIPPLES)
    for _ in range(STEPS):
        lifted = CARRIED * (1 - SHELTERED * torch.sigmoid(14 * (shift(h, 1) - shift(h, -1)))) * (0.85 + 0.3 * torch.rand(h.shape, generator=g, device=DEVICE))
        reach = (HOP + GAIN * h).clamp(1, 60)
        near = reach.floor()
        target, part = (column + near.long()) % RIPPLES, reach - near
        h = h - lifted
        h.scatter_add_(1, target, lifted * (1 - part))
        h.scatter_add_(1, (target + 1) % RIPPLES, lifted * part)
        h = h + CREEP_ALONG * (shift(h, 1) + shift(h, -1) - 2 * h) + CREEP_ACROSS * (shift(h, 0, 1) + shift(h, 0, -1) - 2 * h)
    h = gaussian_blur(F.pad(h[None, None], (8, 8, 8, 8), mode="circular")[0], 1.9, 0.7, density=1)[0, 8:-8, 8:-8]
    return tile((h - h.mean()) / h.std())


def speckle():
    """A tile where every grain has its own tone."""
    g = torch.Generator().manual_seed(91)
    return tile(torch.randn(GRAINS, GRAINS, generator=g).to(DEVICE))


def tile(h):
    return F.pad(h[None, None], (0, 1, 0, 1), mode="circular")[0, 0].contiguous()
