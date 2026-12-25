"""The lake: a spectral ocean surface with reflections, foam and raindrop rings."""

import math

import torch
import torch.nn.functional as F

from ..geometry import CX, FOCAL, frame, WATERLINE
from .core import DEVICE, downsample, gaussian_blur, smoothstep
from .kernels import Kernel

EYE_HEIGHT = 1.75
N = 512
TILE_SIZES = (67.0, 14.3, 3.3)
BAND_CUTS = (0.0, 2 * math.pi / 2.1, 2 * math.pi / 0.42, 2 * math.pi / 0.030)
TILE_ROTATIONS = (0.0, 0.21, -0.33)
MIP_LEVELS = 6
SQUASH = 1.22


class Water:
    """Waves split into three tiled cascades, from swell to ripples, that mix a calm and a stormy spectrum."""

    def __init__(self, n1, n3):
        self.n1, self.n3 = n1, n3
        g = torch.Generator().manual_seed(4)
        wind = (math.cos(-0.62), math.sin(-0.62))
        self.cascades = []
        sum_calm = sum_storm = height_storm = 0.0
        for c, side in enumerate(TILE_SIZES):
            kx = 2 * math.pi * torch.fft.rfftfreq(N, 1.0 / N) / side
            kz = 2 * math.pi * torch.fft.fftfreq(N, 1.0 / N) / side
            kzz, kxx = torch.meshgrid(kz, kx, indexing="ij")
            k = torch.sqrt(kxx**2 + kzz**2).clamp(min=1e-4)
            band = ((k >= BAND_CUTS[c]) & (k < BAND_CUTS[c + 1])).float() * (k * side / N < 2.6)
            co = (kxx * wind[0] + kzz * wind[1]) / k
            cell = (2 * math.pi / side) ** 2

            def spectrum(length, exponent, spread, cutoff):
                return torch.exp(-1.0 / (k * length) ** 2) / k**exponent * (spread + (1 - spread) * co.clamp(min=0) ** 2) * torch.exp(-((k * cutoff) ** 2)) * band * cell

            calm = spectrum(0.16, 3.7, 0.55, 0.010)
            storm = spectrum(2.30, 4.35, 0.10, 0.030)
            sum_calm += float((calm * k**2).sum())
            sum_storm += float((storm * k**2).sum())
            height_storm += float(storm.sum())
            phase = torch.randn(N, N // 2 + 1, 2, generator=g)
            sigma = side / N * 0.62
            filters = torch.stack([torch.exp(-0.5 * (k * sigma * 2**l) ** 2) for l in range(MIP_LEVELS)])
            self.cascades.append(
                dict(
                    side=side, kx=kxx.to(DEVICE), kz=kzz.to(DEVICE), k2=(k**2).to(DEVICE), w=torch.sqrt(9.81 * k + 7.3e-5 * k**3).to(DEVICE),
                    random=torch.view_as_complex(phase).to(DEVICE), calm=calm.to(DEVICE), storm=storm.to(DEVICE), filters=filters.to(DEVICE),
                )
            )
        for o in self.cascades:
            o["calm"] /= sum_calm
            o["storm"] /= sum_storm
            o["damped"] = o["k2"] * o["filters"] ** 2
            o["curved"] = o["k2"] ** 2 * o["filters"][1] ** 2
        self.height_storm = math.sqrt(height_storm / sum_storm)
        tables = dict(TILE=TILE_SIZES, COSINE=[math.cos(a) for a in TILE_ROTATIONS], SINE=[math.sin(a) for a in TILE_ROTATIONS])
        constants = dict(CX=CX, FOCAL=FOCAL, WATERLINE=WATERLINE, EYE_HEIGHT=EYE_HEIGHT, WAVES=N, MIP_LEVELS=MIP_LEVELS, SQUASH=SQUASH)
        self.find_surface, self.refine_surface, self.shade = (Kernel("water", name, tables, **constants) for name in ("find_surface", "refine_surface", "shade"))

    def simulate(self, t, calm, storm):
        """Evolve the wave fields to time ``t``."""
        self.fields, removed, heights, curvatures = [], [], [], []
        for o in self.cascades:
            amp2 = calm**2 * o["calm"] + storm**2 * o["storm"]
            f = torch.sqrt(amp2) * o["random"] * torch.polar(torch.ones_like(o["w"]), -o["w"] * t)
            f = f[None] * o["filters"]
            i = 1j
            spectra = torch.stack((f, i * o["kx"] * f, i * o["kz"] * f, o["k2"] * f))
            field = torch.fft.irfft2(spectra, s=(N, N), norm="forward")
            removed.append((amp2 * o["k2"]).sum() - (amp2 * o["damped"]).sum((1, 2)))
            self.fields.append(F.pad(field, (0, 1, 0, 1), mode="circular"))
            heights.append(amp2.sum())
            curvatures.append((amp2 * o["curved"]).sum())
        self.removed = torch.stack(removed)
        measures = torch.stack(heights + curvatures[:2]).tolist()
        self.rms_height = math.sqrt(sum(measures[:3]))
        self.rms_curvature = math.sqrt(sum(measures[3:]) + 1e-9)

    def surface(self, x, y):
        """Find the distance at which each pixel meets the waves."""
        rows, columns = x.shape
        peak = 2.7 * self.rms_height
        if peak < 0.012:
            return (EYE_HEIGHT * FOCAL / y)[:, None].repeat(1, columns)
        size = (rows + 1) // 2, (columns + 1) // 2
        coarse, output = torch.empty(size, device=DEVICE), torch.empty(rows, columns, device=DEVICE)
        self.find_surface(*size, coarse, x, y, *self.fields[:2], *size, columns, peak, frame.density)
        self.refine_surface(rows, columns, output, coarse, x, y, *self.fields[:2], rows, columns, *size, frame.density)
        return output

    def paint(self, t, camera, mirror, p, horizon, drops):
        """Shade the water below the horizon, reflecting the image ``mirror``."""
        y = (0.1 - camera.h[camera.height :, 0]).clamp(min=0.6)
        x = camera.x[camera.height :]
        strength = p["swell"]
        self.simulate(t * 0.58, 0.0006 + 0.052 * min(strength, 0.5) + 0.038 * smoothstep(0.40, 1.0, strength), 0.142 * smoothstep(0.10, 1.15, strength) * max(strength, 0.0) ** 0.5)
        Z = self.surface(x, y)
        pixel_depth = Z**2 / (FOCAL * EYE_HEIGHT) / frame.density
        jump = F.pad((Z[1:] - Z[:-1]).abs(), (0, 0, 0, 1))
        jump = F.max_pool2d(jump[None], 3, 1, 1)[0]
        dz = torch.maximum(gaussian_blur(jump[None], 1.0, 1.0, density=1)[0], pixel_depth * 0.55).clamp(max=pixel_depth * 6)
        levels = [mirror.contiguous(), gaussian_blur(downsample(mirror, 2), 1.2, 3.0), gaussian_blur(downsample(mirror, 4), 2.6, 8.0), gaussian_blur(downsample(mirror, 8), 4.5, 15.0)]
        rings = torch.tensor(drops or [(0.0,) * 4], device=DEVICE, dtype=torch.float32)
        output = torch.empty(3, *x.shape, device=DEVICE)
        self.shade(
            *x.shape, output, x, y, Z, dz, *self.fields, self.removed, *levels, self.n1, self.n3, p["tone"], horizon, rings, len(drops), *x.shape, *mirror.shape[1:],
            float(t), frame.density, float(camera.angle), float(strength), float(p["heat"]), float(p["silt"]), float(p["light"]), self.rms_height, self.rms_curvature,
        )
        return output
