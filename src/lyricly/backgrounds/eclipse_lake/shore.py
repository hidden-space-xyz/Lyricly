"""The far shore: hills and forest against the light, and the lightning that falls behind them."""

import torch
import torch.nn.functional as F

from ...geometry import CX, frame, W
from ...render.core import DEVICE, gaussian_blur, pixel_centers, sample_noise, smoothstep_t
from .composition import WATERLINE


def build_shore(n3):
    """Draw two rows of hills and the forest, followed by the upper edge of each layer, which catches the light."""
    height = 240
    rows, columns = frame.pixels(height), frame.width
    h = (height - pixel_centers(rows))[:, None].expand(rows, columns)
    x = pixel_centers(columns) - CX
    soft = 0.8 / frame.density
    side = (x.abs() / CX).clamp(0, 1)

    def skyline(s, octaves):
        y = torch.zeros(1, columns, device=DEVICE)
        for f, a in octaves:
            y = y + a * (1 - sample_noise(n3, (x / W * f + s)[None], torch.full((1, columns), s * 3.1, device=DEVICE)).abs() * 1.1)
        return y[0]

    layers = []
    reach = frame.pixels(4)
    for s, center, border, rise, octave_set in (
        (0.13, 9, 128, 1.9, ((0.31, 0.70), (0.83, 0.26), (2.1, 0.04))),
        (0.47, 4, 82, 2.6, ((0.43, 0.70), (1.10, 0.26), (2.9, 0.04))),
    ):
        crest = (center + border * side**rise) * skyline(s, octave_set).clamp(min=0.05)
        crest = F.avg_pool1d(F.pad(crest[None, None], (reach, reach), mode="replicate"), 2 * reach + 1, 1)[0, 0]
        layers.append(smoothstep_t(-soft, soft, crest[None] - h))
    g = torch.Generator().manual_seed(8)
    forest = torch.zeros(rows, columns, device=DEVICE)
    shore = (13 * ((side - 0.60) / 0.40).clamp(0, 1) ** 0.7)[None]
    forest = torch.maximum(forest, smoothstep_t(-soft, soft, shore + 2.0 * sample_noise(n3, x[None] / 700, torch.zeros(1, columns, device=DEVICE)) * (shore > 0.5) - h))
    r = torch.rand(260, 5, generator=g)
    for k in range(260):
        border = 1 - r[k, 0].item() ** 1.5 * 0.40
        sign = 1 if r[k, 1].item() > 0.5 else -1
        x0 = sign * border * CX
        size = (22 + 62 * ((border - 0.60) / 0.40) ** 1.25) * (0.55 + 0.55 * r[k, 2].item())
        foot = 11 * max(0.0, (border - 0.60) / 0.40) ** 0.7
        a, b = int(max(0, x0 + CX - 30) * frame.density), int(min(W, x0 + CX + 30) * frame.density)
        if b - a < 4:
            continue
        hh, xx = h[:, a:b], (x[a:b][None] - x0).expand(rows, b - a)
        u = ((foot + size - hh) / size).clamp(0, 1.02)
        tooth = torch.frac(u * (6 + size / 9) + r[k, 3].item())
        half_width = size * (0.17 + 0.06 * r[k, 4].item()) * u**0.9 * (0.50 + 0.62 * tooth)
        half_width = half_width * (1 + 0.22 * sample_noise(n3, xx / 60 + r[k, 3].item(), hh / 40))
        tree = smoothstep_t(-0.75 * soft, 0.75 * soft, half_width - xx.abs()) * (hh < foot + size) * (hh > 0)
        forest[:, a:b] = torch.maximum(forest[:, a:b], tree)
    layers.append(gaussian_blur(forest[None], 0.5, 0.5)[0])
    layers = torch.stack(layers)
    return torch.cat((layers, (layers - F.pad(layers, (0, 0, max(1, frame.pixels(2)), 0))[:, :rows]).clamp(min=0)))


def lightning_bolt(seed, x0, x1):
    """Draw a branching bolt from ``x0`` at the top to ``x1`` at the horizon."""
    g = torch.Generator().manual_seed(seed)

    def fracture(a, b, levels, amplitude):
        pts = [a, b]
        for _ in range(levels):
            refined = [pts[0]]
            for p, q in zip(pts, pts[1:]):
                d = (torch.rand(2, generator=g) - 0.5) * amplitude
                refined += [((p[0] + q[0]) / 2 + d[0].item(), (p[1] + q[1]) / 2 + d[1].item() * 0.4), q]
            pts, amplitude = refined, amplitude * 0.56
        return pts

    trunk = fracture((x0 / 2, -10), (x1 / 2, WATERLINE / 2 - 12), 6, 110)
    segments = [(p, q, 1.0) for p, q in zip(trunk, trunk[1:])]
    for k in (18, 30, 44):
        a = trunk[k]
        side = 1 if torch.rand(1, generator=g).item() > 0.5 else -1
        branch = fracture(a, (a[0] + side * (50 + 70 * torch.rand(1, generator=g).item()), a[1] + 60 + 60 * torch.rand(1, generator=g).item()), 4, 34)
        segments += [(p, q, 0.45) for p, q in zip(branch, branch[1:])]
    y, x = torch.meshgrid(pixel_centers(frame.rows_above(WATERLINE) // 2), pixel_centers(frame.width // 2), indexing="ij")
    light = torch.zeros_like(x)
    for (ax, ay), (bx, by), f in segments:
        dx, dy = bx - ax, by - ay
        u = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0, 1)
        d2 = (x - ax - u * dx) ** 2 + (y - ay - u * dy) ** 2
        light = torch.maximum(light, f * (torch.exp(-d2 / 0.9) * 2.2 + 0.10 / (1 + d2 / 30)))
    return light
