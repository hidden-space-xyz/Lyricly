"""Shared building blocks: frame geometry, easing, the camera, noise and image sampling.

Positions and lengths are measured in units of a 1920x1080 frame, and the functions that work on images convert
them to pixels. The sky is described by ``x``, the distance to
the centre, and ``h``, the height above the waterline, as seen by a level camera.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..geometry import CX, FOCAL, frame, WATERLINE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def smoothstep(a, b, x):
    """Ease from 0 at ``a`` to 1 at ``b``."""
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


def smoothstep_t(a, b, x):
    """Tensor version of :func:`smoothstep`; ``a`` greater than ``b`` reverses it."""
    u = ((x - a) / (b - a)).clamp(0, 1)
    return u * u * (3 - 2 * u)


def mix(a, b, u):
    return a + (b - a) * u


def keyframes(points, t):
    """Interpolate a list of ``(time, value)`` points with smooth easing."""
    for (a, x), (b, y) in zip(points, points[1:]):
        if t <= b:
            return mix(x, y, smoothstep(a, b, t))
    return points[-1][1]


def three_way(a, b, c, u):
    """Blend three values along ``u``, with the middle one around 0.4."""
    return mix(a, b, smoothstep(0.0, 0.40, u)) if u < 0.40 else mix(b, c, smoothstep(0.40, 0.78, u))


def pixel_centers(count, first=0):
    """Positions of the centres of consecutive rows or columns of pixels."""
    return (torch.arange(first, first + count, device=DEVICE, dtype=torch.float32) + 0.5) / frame.density


def color(*c):
    """Build an RGB constant that broadcasts over an image."""
    return torch.tensor(c, device=DEVICE, dtype=torch.float32).view(-1, 1, 1)


class Camera:
    """A camera on the shore, tilted ``angle`` radians above the horizon."""

    def __init__(self, angle):
        self.angle = angle
        self.horizon_y = WATERLINE + FOCAL * math.tan(min(angle, 1.5))
        self.height = frame.rows_above(self.horizon_y)
        y = pixel_centers(frame.height)
        self.lens = torch.atan((WATERLINE - y) / FOCAL)[:, None]
        self.b = self.lens + angle
        cap = self.b.clamp(max=1.48)
        self.stretch = torch.cos(self.lens) / torch.cos(cap)
        self.h = (FOCAL * torch.tan(cap)).expand(frame.height, frame.width)
        column = pixel_centers(frame.width) - CX
        self.x = column * self.stretch
        self.a = column * torch.cos(self.lens)

    def directions(self):
        """Unit vectors towards every pixel of the sky."""
        a = self.a[: self.height] / FOCAL
        b = self.b[: self.height].expand_as(a)
        return torch.stack((a, torch.sin(b), torch.cos(b)), -1) / torch.sqrt(1 + a**2)[..., None]

    def to_screen(self, x, h):
        """Project sky coordinates onto the frame."""
        if self.angle == 0:
            return CX + x, WATERLINE - h
        b = torch.atan(h / FOCAL)
        lens = (b - self.angle).clamp(-1.4, 1.4)
        return CX + x * torch.cos(b) / torch.cos(lens), WATERLINE - FOCAL * torch.tan(lens)


def direction(x, h, angle):
    """Unit vector towards a point of the frame when the camera is tilted ``angle`` radians."""
    b = math.atan(h / FOCAL) + angle
    a = x / math.hypot(FOCAL, h)
    n = math.hypot(1, a)
    return a / n, math.sin(b) / n, math.cos(b) / n


def noise(seed, n=1024, exponent=1.9, cut=2.0):
    """Tileable 2D fractal noise with zero mean and unit deviation."""
    g = torch.Generator().manual_seed(seed)
    fx = torch.fft.fftfreq(n)[None, :] * n
    fy = torch.fft.fftfreq(n)[:, None] * n
    f = torch.sqrt(fx**2 + fy**2).clamp(min=cut)
    z = torch.fft.fft2(torch.randn(n, n, generator=g)) / f**exponent
    z[0, 0] = 0
    x = torch.fft.ifft2(z).real
    return F.pad(((x - x.mean()) / x.std())[None, None], (0, 1, 0, 1), mode="circular").to(DEVICE)


def sample_noise(tex, u, v):
    """Read a tileable texture at coordinates measured in tiles."""
    n = tex.shape[-1] - 1
    grid = torch.stack((torch.remainder(u, 1.0), torch.remainder(v, 1.0)), -1)
    grid = grid * (2.0 * n / (n + 1)) - 1.0 + 1.0 / (n + 1)
    return F.grid_sample(tex, grid.view(1, -1, u.shape[-1], 2), mode="bilinear", padding_mode="border", align_corners=False).view(u.shape)


def sample_image(img, px, py, border="zeros"):
    """Read an image at the given positions, measured from its corner."""
    height, width = (size / frame.density for size in img.shape[-2:])
    grid = torch.stack((px / width * 2 - 1, py / height * 2 - 1), -1)[None]
    return F.grid_sample(img[None], grid, mode="bilinear", padding_mode=border, align_corners=False)[0]


_kernels = {}


def kernel(sigma):
    key = round(sigma * 8) / 8
    if key not in _kernels:
        r = max(1, int(key * 2.6))
        x = torch.arange(-r, r + 1, device=DEVICE, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / max(key, 0.1)) ** 2)
        _kernels[key] = k / k.sum()
    return _kernels[key]


def gaussian_blur(img, sx, sy, density=None):
    """Blur an image with separate horizontal and vertical deviations; ``density=1`` measures them in pixels."""
    c = img.shape[0]
    density = density or frame.density
    kx, ky = kernel(sx * density), kernel(sy * density)
    x = img[None]
    x = F.conv2d(F.pad(x, (len(kx) // 2,) * 2 + (0, 0), mode="replicate"), kx.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0) + (len(ky) // 2,) * 2, mode="replicate"), ky.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return x[0]


def downsample(img, f):
    return F.avg_pool2d(img[None], f, ceil_mode=True)[0]


def upsample(img, height, width):
    return F.interpolate(img[None], (height, width), mode="bilinear", align_corners=False)[0]


def read_png(path):
    """Read a grayscale PNG into a tensor."""
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("L"))).to(DEVICE)


def splat(canvas, px, py, weight):
    """Add weighted points to a canvas with bilinear coverage, keeping their light at any resolution."""
    px, py, weight = px * frame.density, py * frame.density, weight * frame.density**2
    height, width = canvas.shape[-2:]
    x0, y0 = torch.floor(px - 0.5), torch.floor(py - 0.5)
    fx, fy = px - 0.5 - x0, py - 0.5 - y0
    x, y = torch.stack((x0, x0 + 1, x0, x0 + 1)), torch.stack((y0, y0, y0 + 1, y0 + 1))
    w = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
    w = w * ((x >= 0) & (x < width) & (y >= 0) & (y < height))
    index = y.clamp(0, height - 1).long() * width + x.clamp(0, width - 1).long()
    canvas.view(-1, height * width).index_add_(1, index.view(-1), (weight.reshape(-1, 1, len(px)) * w).flatten(1))


def noise3d(seed, n=128, exponent=2.6, cut=2.5):
    """Tileable 3D fractal noise."""
    g = torch.Generator().manual_seed(seed)
    f = torch.fft.fftfreq(n) * n
    r = torch.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2).clamp(min=cut)
    z = torch.fft.fftn(torch.randn(n, n, n, generator=g)) / r**exponent
    z[0, 0, 0] = 0
    x = torch.fft.ifftn(z).real
    return ((x - x.mean()) / x.std()).to(DEVICE)


def cells3d(seed, cells, n=128):
    """Tileable 3D cellular noise, brightest at the cell centres."""
    g = torch.Generator().manual_seed(seed)
    points = torch.rand(cells, cells, cells, 3, generator=g).to(DEVICE)
    c = (torch.arange(n, device=DEVICE) + 0.5) / n * cells
    pos = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1)
    base = torch.floor(pos)
    nearest = torch.full((n, n, n), 9.0, device=DEVICE)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                neighbor = base + torch.tensor([dx, dy, dz], device=DEVICE)
                k = torch.remainder(neighbor, cells).long()
                q = neighbor + points[k[..., 0], k[..., 1], k[..., 2]]
                nearest = torch.minimum(nearest, ((q - pos) ** 2).sum(-1))
    return 1 - torch.sqrt(nearest).clamp(max=1)


def wrap3d(v):
    """Repeat the first slice of a volume at the end so that it tiles when interpolated."""
    return F.pad(v[None], (0, 1, 0, 1, 0, 1), mode="circular") if v.dim() == 4 else F.pad(v[None, None], (0, 1, 0, 1, 0, 1), mode="circular")


def sample_noise3d(vol, x, y, z):
    """Read a tileable volume at coordinates measured in tiles."""
    n = vol.shape[-1] - 1
    m = torch.stack((torch.remainder(x, 1.0), torch.remainder(y, 1.0), torch.remainder(z, 1.0)), -1)
    m = m * (2.0 * n / (n + 1)) - 1.0 + 1.0 / (n + 1)
    return F.grid_sample(vol, m.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=False).view(vol.shape[1], *x.shape)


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
    y, x = torch.meshgrid(pixel_centers(frame.waterline // 2), pixel_centers(frame.width // 2), indexing="ij")
    light = torch.zeros_like(x)
    for (ax, ay), (bx, by), f in segments:
        dx, dy = bx - ax, by - ay
        u = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0, 1)
        d2 = (x - ax - u * dx) ** 2 + (y - ay - u * dy) ** 2
        light = torch.maximum(light, f * (torch.exp(-d2 / 0.9) * 2.2 + 0.10 / (1 + d2 / 30)))
    return light
