"""The Moon as it is seen from the Earth: its seas and its brightest craters are in their real places."""

import math

import torch
import torch.nn.functional as F

from ...geometry import frame
from ...render.core import DEVICE, noise3d

SMALLEST_SIZE = 1024
TILT = -24.0
CRATERS, SMALLEST, LARGEST = 1300, 0.45, 3.4
SEAS = (
    (-16, 33, 18.5, 0.92), (18, 27, 11.0, 0.95), (30, 9, 13.0, 1.0), (24, 4, 7.0, 1.0), (59, 17, 7.6, 1.0), (51, -7, 10.0, 0.88), (47, -15, 5.0, 0.8), (35, -15, 5.6, 0.9),
    (-16, -20, 11.0, 0.85), (-9, -13, 6.0, 0.75), (-39, -24, 6.6, 1.0), (-23, -10, 6.5, 0.9), (-58, 17, 14.0, 1.0), (-47, 3, 12.0, 0.95), (-52, 33, 11.0, 0.95), (-62, 44, 7.0, 0.8), (-34, 13, 9.0, 0.85),
    (4, 13, 4.6, 0.85), (1, 2, 3.6, 0.7), (-31, 6, 7.0, 0.8), (-36, 55, 4.4, 0.8), (-20, 57, 4.4, 0.8), (-3, 57, 4.2, 0.8), (14, 56, 4.0, 0.75), (29, 55, 3.8, 0.7), (-32, 45, 5.0, 0.9),
    (-68, -5, 2.6, 1.0), (-9, 51, 1.8, 1.0), (88, 13, 5.0, 0.7), (87, -2, 5.0, 0.6), (81, 57, 4.0, 0.7),
)
RAYED = ((-11.4, -43.3, 1.9, 62.0, 1.0), (-20.1, 9.6, 1.9, 17.0, 0.75), (-38.0, 8.1, 0.9, 13.0, 0.75), (-47.5, 23.7, 0.9, 8.0, 1.0), (46.8, 16.1, 0.7, 9.0, 0.7), (61.0, -8.9, 2.4, 9.0, 0.35), (-63.8, 9.0, 0.8, 9.0, 0.5))


def place(longitude, latitude):
    """Point of the surface with some coordinates in degrees, towards the right, up and towards the Earth."""
    a, b = math.radians(longitude), math.radians(latitude)
    return math.cos(b) * math.sin(a), math.sin(b), math.cos(b) * math.cos(a)


def rough(volume, points, scale, offset=0.0):
    """Noise at some points of the surface."""
    grid = torch.remainder(points * scale + offset, 2.0) - 1
    return F.grid_sample(volume[None, None], grid[None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]


def draw_moon(moon):
    """The lit disc, with as many pixels as it takes on the screen."""
    pixels = max(16, 2 * round(1.2 * 1.02 * moon.radius * frame.density))
    side = max(SMALLEST_SIZE, 512 * math.ceil(pixels / 512))
    axis = (torch.arange(side, device=DEVICE) + 0.5) / side * 2.04 - 1.02
    x, y = axis[None, :].expand(side, side), -axis[:, None].expand(side, side)
    far = torch.sqrt(x * x + y * y)
    z = torch.sqrt((1 - far * far).clamp(min=1e-4))
    c, s = math.cos(math.radians(TILT)), math.sin(math.radians(TILT))
    surface = torch.stack((c * x + s * y, c * y - s * x, z), -1)
    volume = noise3d(907, 128, 2.7, 1.5)
    wide, medium, fine = (rough(volume, surface, scale, offset) for scale, offset in ((0.55, 0.1), (1.7, 0.7), (5.3, 0.3)))

    def away(longitude, latitude):
        return torch.rad2deg(torch.acos((surface @ torch.tensor(place(longitude, latitude), device=DEVICE, dtype=torch.float32)).clamp(-1, 1)))

    land = torch.ones_like(x)
    for longitude, latitude, size, depth in SEAS:
        border = away(longitude, latitude) + 1.7 * medium + 1.1 * fine + 1.2 * wide
        land = land * (1 - depth * torch.sigmoid((size - border) / 0.55))
    sea = 1 - land
    albedo = (0.92 + 0.050 * wide + 0.060 * medium + 0.050 * fine) * (1 - sea) + (0.36 + 0.040 * wide + 0.035 * medium + 0.020 * fine) * sea
    g = torch.Generator().manual_seed(1969)
    height = torch.zeros_like(x)
    step = 2.04 / side
    for _ in range(CRATERS):
        px, py, luck = (float(v) for v in torch.rand(3, generator=g))
        px, py = 2 * px - 1, 2 * py - 1
        size = math.radians(SMALLEST * (1 - luck * (1 - (SMALLEST / LARGEST) ** 2)) ** -0.5)
        if px * px + py * py > 0.985:
            continue
        i, j, reach = int((px + 1.02) / step), int((1.02 - py) / step), int(1.8 * size / step) + 2
        box = slice(max(j - reach, 0), j + reach), slice(max(i - reach, 0), i + reach)
        center = torch.stack((x[min(j, side - 1), min(i, side - 1)], y[min(j, side - 1), min(i, side - 1)], z[min(j, side - 1), min(i, side - 1)]))
        d = torch.linalg.norm(torch.stack((x[box] - center[0], y[box] - center[1], z[box] - center[2])), dim=0) / size
        bowl = torch.where(d < 1, 0.55 * (d.clamp(max=1) ** 2.4 - 1) + 0.22, 0.22 * torch.exp(-((d - 1) / 0.24)))
        height[box] += size * 0.42 * bowl * (1 - 0.72 * sea[box])
        albedo[box] *= 1 + 0.05 * torch.exp(-(((d - 1) / 0.25) ** 2)) - 0.04 * torch.sigmoid((0.8 - d) / 0.08)
    for longitude, latitude, size, reach, strength in RAYED:
        d = away(longitude, latitude)
        spot = torch.tensor(place(longitude, latitude), device=DEVICE, dtype=torch.float32)
        east = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0], device=DEVICE), spot)
        east = east / torch.linalg.norm(east)
        angle = torch.atan2(surface @ torch.linalg.cross(spot, east), surface @ east)
        streaks = sum(w * torch.cos(n * angle + 2.3 * n + 0.35 * torch.sin(d / 9 + n)) for n, w in ((3, 0.5), (7, 0.7), (11, 0.8), (17, 0.6), (26, 0.35)))
        rays = torch.sigmoid((streaks - 0.75) / 0.22) * torch.exp(-d / (0.55 * reach)) * torch.sigmoid((reach - d) / (0.12 * reach)) * (0.75 + 0.25 * fine)
        albedo += strength * (0.34 * rays + 0.30 * torch.exp(-((d / (1.6 * size)) ** 2)))
    height += 0.0011 * (1 - 0.7 * sea) * fine
    slope_x = (torch.roll(height, -1, 1) - torch.roll(height, 1, 1)) / (2 * step)
    slope_y = (torch.roll(height, 1, 0) - torch.roll(height, -1, 0)) / (2 * step)
    normal = torch.stack((x, y, z), -1) - torch.stack((slope_x, slope_y, torch.zeros_like(x)), -1) * z[..., None].clamp(min=0.25)
    normal = normal / torch.linalg.norm(normal, dim=-1, keepdim=True)
    phase, high = math.radians(moon.phase), math.radians(moon.sun)
    sun = torch.tensor([-math.sin(phase) * math.cos(high), math.sin(phase) * math.sin(high), math.cos(phase)], device=DEVICE, dtype=torch.float32)
    lit, seen = (normal @ sun).clamp(min=0), z.clamp(min=0.05)
    light = (albedo * (1.9 * lit / (lit + seen + 1e-3)).clamp(max=1.12)).clamp(max=1.2) * torch.sigmoid((1 - far) / (0.6 * step))
    return F.interpolate(light[None, None], (pixels, pixels), mode="area")[0, 0].contiguous()
