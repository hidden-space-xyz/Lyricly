"""The eclipsed sun: corona, flames, chromosphere and prominences."""

import torch

from ...render.core import DEVICE
from .composition import DISC_RADIUS
from .kernels import load


class Eclipse:
    """A black disc resting on the horizon, surrounded by light that turns into fire."""

    def __init__(self, n1, n2, n3):
        self.n1, self.n2, self.n3 = n1, n2, n3
        g = torch.Generator().manual_seed(12)
        r = torch.rand(15, 5, generator=g)
        petals = [
            ((k + 0.15 + 0.7 * a) / 15, 0.034 + 0.046 * width**1.5, 0.14 + 0.20 * length**1.4, 0.62 + 0.38 * strength, phase * 6.28)
            for k, (a, width, length, strength, phase) in enumerate(r.tolist())
        ]
        r = torch.rand(14, 6, generator=g)
        arches = [
            (0.03 + 0.94 * a, 0.010 + 0.022 * half_width, 0.020 + 0.075 * height**1.4, phase * 6.28, 0.09 + 0.10 * pace, threshold)
            for a, half_width, height, phase, pace, threshold in r.tolist()
        ]
        self.petals, self.arches = (torch.tensor(rows, device=DEVICE, dtype=torch.float32) for rows in (petals, arches))
        self.kernel, = load("corona", "corona")

    def corona(self, t, x, h, p, colors):
        """Return the light of the corona, the mask of the moon and the distance to the centre in disc radii."""
        rows, columns = x.shape
        light = torch.empty(3, rows, columns, device=DEVICE)
        moon, rho = (torch.empty(rows, columns, device=DEVICE) for _ in range(2))
        levels = (float(p[key]) for key in ("fire", "hit", "wind", "flow", "light"))
        self.kernel(
            rows, columns, light, moon, rho, x, h[:, 0].contiguous(), self.n1, self.n2, self.n3, self.petals, len(self.petals), self.arches, len(self.arches), colors,
            rows, columns, float(t), DISC_RADIUS * p["zoom"], *levels,
        )
        return light, moon, rho
