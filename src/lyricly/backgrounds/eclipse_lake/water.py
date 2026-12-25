"""The lake: a spectral ocean surface with reflections, foam and raindrop rings."""

import math

import torch
import torch.nn.functional as F

from ...easing import smoothstep
from ...geometry import FOCAL, frame
from ...render.core import DEVICE, downsample, gaussian_blur
from .kernels import load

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
        cascades = []
        sum_calm = sum_storm = 0.0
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
            phase = torch.randn(N, N // 2 + 1, 2, generator=g)
            sigma = side / N * 0.62
            filters = torch.stack([torch.exp(-0.5 * (k * sigma * 2**l) ** 2) for l in range(MIP_LEVELS)])
            cascades.append((kxx, kzz, k**2, torch.sqrt(9.81 * k + 7.3e-5 * k**3), phase, calm, storm, filters))
        kx, kz, k2, w, phases, calm, storm, filters = (torch.stack(values) for values in zip(*cascades))
        calm, storm = calm / sum_calm, storm / sum_storm
        self.waves = [values.contiguous().to(DEVICE) for values in (kx, kz, k2, w, phases, calm, storm, filters)]
        self.measures = []
        for power in (calm.double(), storm.double()):
            slopes = power * k2
            removed = slopes.sum((1, 2))[:, None] - (slopes[:, None] * filters**2).sum((2, 3))
            curved = (slopes * k2 * filters[:, 1] ** 2).sum((1, 2))
            self.measures.append((removed.float().to(DEVICE), float(power.sum()), float(curved[:2].sum())))
        tables = dict(TILE=TILE_SIZES, COSINE=[math.cos(a) for a in TILE_ROTATIONS], SINE=[math.sin(a) for a in TILE_ROTATIONS])
        self.spectrum, self.find_surface, self.refine_surface, self.shade = load(
            "water", "spectrum", "find_surface", "refine_surface", "shade", tables=tables, EYE_HEIGHT=EYE_HEIGHT, WAVES=N, MIP_LEVELS=MIP_LEVELS, SQUASH=SQUASH
        )

    def simulate(self, t, calm, storm):
        """Evolve the wave fields to time ``t``."""
        rows, columns = N, N // 2 + 1
        spectra = torch.empty(3, 4, MIP_LEVELS, rows, columns, dtype=torch.complex64, device=DEVICE)
        self.spectrum(rows, columns, spectra, *self.waves, rows, columns, float(t), float(calm), float(storm))
        fields = torch.fft.irfft2(spectra, s=(N, N), norm="forward")
        self.fields = F.pad(fields.flatten(0, 1), (0, 1, 0, 1), mode="circular").unflatten(0, (3, 4)).unbind()
        (removed_calm, height_calm, curved_calm), (removed_storm, height_storm, curved_storm) = self.measures
        self.removed = calm**2 * removed_calm + storm**2 * removed_storm
        self.rms_height = math.sqrt(calm**2 * height_calm + storm**2 * height_storm)
        self.rms_curvature = math.sqrt(calm**2 * curved_calm + storm**2 * curved_storm + 1e-9)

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
