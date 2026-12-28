"""The night sky: stars, shooting stars, volumetric clouds and lightning."""

import math

import torch
import torch.nn.functional as F

from ..easing import mix
from ..geometry import CX, FOCAL, frame, W
from .core import cells3d, color, DEVICE, downsample, gaussian_blur, noise3d, pixel_centers, sample_noise, upsample, wrap3d
from .kernels import load

CLOUD_BASE, CLOUD_TOP = 1500.0, 2900.0
GRID_STEP = 3
KEY_STRIDE = 6


def normalize(v):
    """Scale a vector to unit length."""
    n = math.sqrt(sum(a * a for a in v))
    return tuple(a / n for a in v)


class Sky:
    """A fixed dome of stars behind clouds that drift with the wind."""

    def __init__(self, n1, n3, horizon):
        self.n1, self.n3 = n1, n3
        self.prepare_stars(horizon)
        self.prepare_clouds()
        self.cloud_keys = {}

    def prepare_stars(self, horizon):
        g = torch.Generator().manual_seed(2024)
        groups = []
        for n, smallest, exponent, cap in ((52000, 0.016, 0.42, 0.16), (7000, 0.060, 0.62, 1.5), (520, 0.70, 0.55, 4.6)):
            v = torch.randn(n, 3, generator=g).to(DEVICE)
            v = v / v.norm(dim=1, keepdim=True)
            v[:, 1] = v[:, 1].abs()
            clump = sample_noise(self.n1, (v[:, 0] * 0.55 + 0.31)[None], (v[:, 2] * 0.55 + v[:, 1] * 0.40)[None])[0]
            kept = torch.rand(n, generator=g).to(DEVICE) < (0.70 + 0.09 * clump).clamp(0.4, 1.0)
            u = torch.rand(n, generator=g).clamp(min=1e-4).to(DEVICE)
            groups.append(torch.cat((v, (smallest * u ** (-exponent)).clamp(max=cap)[:, None]), 1)[kept])
        merged = torch.cat(groups)
        n = len(merged)
        kind = torch.rand(n, 1, generator=g)
        cold, warm = torch.tensor([[0.84, 0.91, 1.0]]), torch.tensor([[1.0, 0.93, 0.84]])
        tint = (cold + (warm - cold) * kind**1.8).to(DEVICE)
        self.catalogue = torch.cat((merged, tint, torch.rand(n, 4, generator=g).to(DEVICE)), 1)
        self.scatter_stars, = load("stars", "stars", HORIZON=horizon)

    def stars(self, t, m):
        """Draw the twinkling stars."""
        canvas = torch.zeros(3, m.height, frame.width, device=DEVICE)
        self.scatter_stars.scatter(len(self.catalogue), canvas, self.catalogue, len(self.catalogue), m.height, frame.width, float(t), math.cos(m.angle), math.sin(m.angle))
        factor = int(2 * frame.density)
        halo = downsample((canvas - 0.5 * frame.density**2).clamp(min=0), factor)
        halo = upsample(gaussian_blur(halo, 7.0, 7.0, density=frame.density / factor), m.height, frame.width)
        return gaussian_blur(canvas, 0.72, 0.72) * 1.9 + gaussian_blur(canvas, 2.6, 2.6) * 1.1 + halo * 1.4

    def shooting_star(self, u, origin, target, tail, m):
        """Draw a meteor at the fraction ``u`` of its path, or return ``None`` when it is not visible."""
        cosine = sum(p * q for p, q in zip(origin, target))
        arc = math.acos(cosine)
        length = arc * FOCAL
        if not 0 < u < 1 + tail / length:
            return None
        tangent = normalize([q - cosine * p for p, q in zip(origin, target)])
        axis = (origin[1] * tangent[2] - origin[2] * tangent[1], origin[2] * tangent[0] - origin[0] * tangent[2], origin[0] * tangent[1] - origin[1] * tangent[0])
        r = m.directions() @ torch.tensor([origin, tangent, axis], device=DEVICE, dtype=torch.float32).T
        s = length * u - FOCAL * torch.atan2(r[..., 1], r[..., 0])
        d = FOCAL * r[..., 2]
        behind = (s / tail).clamp(0, 1)
        width = 1.5 * (1 - 0.72 * behind) + 0.25
        trail = torch.exp(-((d / width) ** 2)) * (1 - behind) ** 2.4 * (s > 0)
        glow = torch.exp(-((d / (width * 4.2)) ** 2)) * (1 - behind) ** 3.6 * (s > 0) * 0.13
        r2 = s**2 + d**2
        head = torch.exp(-r2 / 5.0) * 2.2 + 0.20 / (1 + r2 / 34)
        flicker = 0.88 + 0.12 * math.sin(u * 87)
        tone = mix(color(1.0, 0.99, 0.95), color(0.42, 0.78, 1.0), (behind * 1.6).clamp(0, 1))
        return ((trail * 1.5 + glow) * tone + head * color(1.0, 0.99, 0.94)) * flicker

    def prepare_clouds(self):
        p = noise3d(7, 128, 2.75, 2.2)
        p = (0.5 + 0.23 * p).clamp(0, 1)
        w = 0.60 * cells3d(1, 4) + 0.27 * cells3d(2, 9) + 0.13 * cells3d(3, 18)
        w = (w - w.min()) / (w.max() - w.min())
        cloud_shape = ((p - (w - 1) * 0.0 - 0.38 * (1 - w)) / (1 - 0.38 * (1 - w))).clamp(0, 1)
        self.cloud_shape = wrap3d(cloud_shape)
        d = 0.55 * cells3d(4, 6, 96) + 0.30 * cells3d(5, 13, 96) + 0.15 * cells3d(6, 25, 96)
        self.cloud_detail = wrap3d((d - d.min()) / (d.max() - d.min()))
        self.march_kernel, = load(
            "clouds", "march", GRID_STEP=GRID_STEP, CLOUD_BASE=CLOUD_BASE, CLOUD_TOP=CLOUD_TOP,
            SHAPE_SIZE=self.cloud_shape.shape[-1] - 1, DETAIL_SIZE=self.cloud_detail.shape[-1] - 1,
        )

    def march(self, start, stop, coverage, wind):
        """March through the cloud layer for a band of rows and return light, ambient light and transmittance.

        The sky is empty when the ``coverage`` is 0.
        """
        rows, columns = stop - start, W // GRID_STEP + 2
        if coverage <= 0:
            return color(0.0, 0.0, 1.0).expand(3, rows, columns)
        output = torch.empty(3, rows, columns, device=DEVICE)
        self.march_kernel(rows, columns, output, self.n1, self.cloud_shape, self.cloud_detail, start, rows, columns, float(coverage), float(wind))
        return output

    def clouds(self, n, coverage_at, drift, angles, m):
        """Interpolate the clouds between keyframes computed every few frames."""
        k0 = n // KEY_STRIDE
        cloud_keys = []
        for k in (k0, k0 + 1):
            if k not in self.cloud_keys:
                q = min(k * KEY_STRIDE, len(drift) - 1)
                near = angles[max(0, q - KEY_STRIDE) : q + KEY_STRIDE + 1]
                start = max(0, int((float(near.min()) - 0.355) * FOCAL / GRID_STEP) - 3)
                stop = math.ceil((float(near.max()) + 0.556) * FOCAL / GRID_STEP) + 3
                self.cloud_keys[k] = (start, gaussian_blur(self.march(start, stop, coverage_at(q), float(drift[q])), 0.8, 0.8, density=1))
            cloud_keys.append(self.cloud_keys[k])
        for k in [k for k in self.cloud_keys if k < k0]:
            del self.cloud_keys[k]
        u = (n % KEY_STRIDE) / KEY_STRIDE
        start = max(d for d, _ in cloud_keys)
        stop = min(d + c.shape[1] for d, c in cloud_keys)
        before, after = (c[:, start - d : stop - d] for d, c in cloud_keys)
        c = before * (1 - u) + after * u
        x, h = m.a[: m.height], FOCAL * m.b[: m.height].expand(m.height, frame.width)
        grid = torch.stack(((x + CX + GRID_STEP) / (c.shape[2] * GRID_STEP) * 2 - 1, (h / GRID_STEP - start) / (stop - start) * 2 - 1), -1)[None]
        return F.grid_sample(c[None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0].clamp(min=0)


def lightning_bolt(seed, x0, x1, foot, horizon):
    """Draw at half size a branching bolt from ``x0`` at the top to ``x1`` at the height ``foot`` of the frame."""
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

    trunk = fracture((x0 / 2, -10), (x1 / 2, foot / 2), 6, 110)
    segments = [(p, q, 1.0) for p, q in zip(trunk, trunk[1:])]
    for k in (18, 30, 44):
        a = trunk[k]
        side = 1 if torch.rand(1, generator=g).item() > 0.5 else -1
        branch = fracture(a, (a[0] + side * (50 + 70 * torch.rand(1, generator=g).item()), a[1] + 60 + 60 * torch.rand(1, generator=g).item()), 4, 34)
        segments += [(p, q, 0.45) for p, q in zip(branch, branch[1:])]
    y, x = torch.meshgrid(pixel_centers(frame.rows_above(horizon) // 2), pixel_centers(frame.width // 2), indexing="ij")
    light = torch.zeros_like(x)
    for (ax, ay), (bx, by), f in segments:
        dx, dy = bx - ax, by - ay
        u = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0, 1)
        d2 = (x - ax - u * dx) ** 2 + (y - ay - u * dy) ** 2
        light = torch.maximum(light, f * (torch.exp(-d2 / 0.9) * 2.2 + 0.10 / (1 + d2 / 30)))
    return light
