"""The lake: a spectral ocean surface with reflections, foam and raindrop rings."""

import math

import torch
import torch.nn.functional as F

from ..geometry import FOCAL, frame, WATERLINE
from .core import color, DEVICE, downsample, gaussian_blur, mix, sample_image, sample_noise, smoothstep, smoothstep_t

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
                    texel=side / N, cos=math.cos(TILE_ROTATIONS[c]), sine=math.sin(TILE_ROTATIONS[c]),
                )
            )
        for o in self.cascades:
            o["calm"] /= sum_calm
            o["storm"] /= sum_storm
            o["damped"] = o["k2"] * o["filters"] ** 2
            o["curved"] = o["k2"] ** 2 * o["filters"][1] ** 2
        self.height_storm = math.sqrt(height_storm / sum_storm)
        self.taps = color(-0.42, -0.14, 0.14, 0.42)

    def simulate(self, t, calm, storm):
        """Evolve the wave fields to time ``t``."""
        self.fields, heights, curvatures = [], [], []
        for o in self.cascades:
            amp2 = calm**2 * o["calm"] + storm**2 * o["storm"]
            f = torch.sqrt(amp2) * o["random"] * torch.polar(torch.ones_like(o["w"]), -o["w"] * t)
            f = f[None] * o["filters"]
            i = 1j
            spectra = torch.stack((f, i * o["kx"] * f, i * o["kz"] * f, o["k2"] * f))
            field = torch.fft.irfft2(spectra, s=(N, N), norm="forward")
            removed = (amp2 * o["k2"]).sum() - (amp2 * o["damped"]).sum((1, 2))
            self.fields.append((F.pad(field, (0, 1, 0, 1), mode="circular")[None], removed))
            heights.append(amp2.sum())
            curvatures.append((amp2 * o["curved"]).sum())
        measures = torch.stack(heights + curvatures[:2]).tolist()
        self.rms_height = math.sqrt(sum(measures[:3]))
        self.rms_curvature = math.sqrt(sum(measures[3:]) + 1e-9)

    def tap(self, c, X, Z, footprint, channels=slice(None)):
        """Sample the fields of one cascade, filtered to the size that a pixel covers on the water."""
        o = self.cascades[c]
        level = torch.log2((footprint / o["texel"]).clamp(min=1.0)).clamp(max=MIP_LEVELS - 1)
        u = (X * o["cos"] + Z * o["sine"]) / o["side"]
        v = (-X * o["sine"] + Z * o["cos"]) / o["side"]
        n = N + 1
        scale = 2.0 * N / n
        grid = torch.stack(
            (torch.remainder(u, 1.0) * scale - 1 + 1 / n, torch.remainder(v, 1.0) * scale - 1 + 1 / n, (level / (MIP_LEVELS - 1) * 2 * (MIP_LEVELS - 1) / MIP_LEVELS - 1 + 1 / MIP_LEVELS).expand_as(u)), -1
        )
        r = F.grid_sample(self.fields[c][0][:, channels], grid.view(1, -1, *X.shape[-2:], 3), mode="bilinear", padding_mode="border", align_corners=False).view(-1, *X.shape)
        return r, level

    def height_at(self, X, Z, step_z):
        """Height of the surface at a point of the lake."""
        s = 0.0
        for c in (0, 1):
            r, _ = self.tap(c, X, Z, step_z, slice(0, 1))
            s = s + r[0]
        return s / (1 + (Z / 260) ** 2)

    def surface(self, x, y):
        """Find the distance at which each pixel meets the waves."""
        slope = y / FOCAL
        plane = EYE_HEIGHT / slope
        peak = 2.7 * self.rms_height
        if peak < 0.012:
            return plane
        f = 2
        xs, inc = x[::f, ::f] / FOCAL, slope[::f, ::f]
        za, zb = (EYE_HEIGHT - peak) / inc, (EYE_HEIGHT + peak) / inc
        steps = 20
        dz = (zb - za) / steps
        z = za + dz * torch.arange(steps + 1, device=DEVICE, dtype=torch.float32)[:, None, None]
        d = EYE_HEIGHT - inc * z - self.height_at(xs * z, z, dz * 0.6 + z / FOCAL * f / frame.density)
        hits = d <= 0
        k = hits.int().argmax(0, keepdim=True)
        z_prev = torch.cat((za[None], z[:-1])).gather(0, k)[0]
        d_prev = torch.cat((torch.full_like(d[:1], peak), d[:-1])).gather(0, k)[0]
        u = (d_prev / (d_prev - d.gather(0, k)[0] + 1e-6)).clamp(0, 1)
        solution = torch.where(hits.any(0), z_prev + (z.gather(0, k)[0] - z_prev) * u, zb)
        z = F.interpolate(solution[None, None], x.shape, mode="bilinear", align_corners=False)[0, 0]
        dx = x / FOCAL
        for turn in range(3):
            h = gradient = 0.0
            fade = 1 / (1 + (z / 260) ** 2)
            for c in (0, 1):
                r, _ = self.tap(c, dx * z, z, (z / FOCAL * 2.0 + z**2 / (FOCAL * EYE_HEIGHT) * 0.22) / frame.density, slice(0, 3))
                o = self.cascades[c]
                h = h + r[0]
                gradient = gradient + (r[1] * o["cos"] - r[2] * o["sine"]) * dx + r[1] * o["sine"] + r[2] * o["cos"]
            missing = EYE_HEIGHT - slope * z - h * fade
            advance = missing / (slope + gradient * fade).clamp(min=slope * 0.45)
            z = z + advance.clamp(min=-z * 0.06, max=z * 0.06) * (1.0 if turn else 0.8)
        return z

    def paint(self, t, camera, mirror, p, horizon, drops):
        """Shade the water below the horizon, reflecting the image ``mirror``."""
        y = (0.1 - camera.h[camera.height :]).clamp(min=0.6)
        x = camera.x[camera.height :]
        strength = p["swell"]
        self.simulate(t * 0.58, 0.0006 + 0.052 * min(strength, 0.5) + 0.038 * smoothstep(0.40, 1.0, strength), 0.142 * smoothstep(0.10, 1.15, strength) * max(strength, 0.0) ** 0.5)
        Z = self.surface(x, y)
        dirx, diry = x / FOCAL, -y / FOCAL
        lateral = Z / FOCAL / frame.density
        grazing = Z**2 / (FOCAL * EYE_HEIGHT)
        pixel_depth = grazing / frame.density
        jump = F.pad((Z[1:] - Z[:-1]).abs(), (0, 0, 0, 1))
        jump = F.max_pool2d(jump[None], 3, 1, 1)[0]
        dz = torch.maximum(gaussian_blur(jump[None], 1.0, 1.0, density=1)[0], pixel_depth * 0.55).clamp(max=pixel_depth * 6)
        ax = az = curvature = height = loss = 0.0
        zz = Z + dz * self.taps
        xx = dirx * zz
        footprint = torch.maximum(lateral * 1.6, dz * mix(0.24, 0.42, min(strength, 1.0)))
        for c in range(3):
            r, level = self.tap(c, xx, zz, footprint)
            cascade = self.cascades[c]
            ax = ax + r[1] * cascade["cos"] - r[2] * cascade["sine"]
            az = az + r[1] * cascade["sine"] + r[2] * cascade["cos"]
            if c < 2:
                curvature = curvature + r[3].mean(0)
                height = height + r[0].mean(0)
            table = self.fields[c][1]
            n0 = level.floor().long().clamp(max=MIP_LEVELS - 1)
            n1 = (n0 + 1).clamp(max=MIP_LEVELS - 1)
            loss = loss + table[n0] + (table[n1] - table[n0]) * (level - n0)
        sx, sz, square = ax.mean(0), az.mean(0), (az**2).mean(0)
        loss = loss * 0.5 + (square - sz**2).clamp(min=0)
        if drops:
            x0, z0, d, f0 = torch.tensor(drops, device=DEVICE, dtype=torch.float32).T[..., None, None]
            rx, rz = dirx * Z - x0, Z - z0
            r = torch.sqrt(rx**2 + rz**2) + 1e-3
            u, v = r - 0.62 * d, r - 0.42 * d
            train = torch.sin(26 * u) * torch.exp(-((u / 0.16) ** 2)) + 0.6 * torch.sin(17 * v) * torch.exp(-((v / 0.20) ** 2))
            wave = train * (f0 * 0.085 * torch.exp(-0.75 * d)) / torch.sqrt(1 + 2.2 * r) * torch.exp(-0.5 * (26 * dz * 0.45) ** 2) / r
            sx, sz = sx + (wave * rx).sum(0), sz + (wave * rz).sum(0)
        nn = 1 / torch.sqrt(1 + sx**2 + sz**2)
        dn = 1 / torch.sqrt(1 + dirx**2 + diry**2)
        dot = (-dirx * sx + diry - sz) * nn * dn
        cosine = (-dot).clamp(0.0, 1.0)
        rx = dirx * dn + 2 * cosine * nn * -sx
        ry = diry * dn + 2 * cosine * nn
        rz = dn - 2 * cosine * nn * sz
        rz = rz.clamp(min=0.06)
        eh = FOCAL * ry / rz * SQUASH
        below = smoothstep_t(14, -80, eh)
        eh = torch.where(eh < 0, -0.35 * eh, eh)
        roughness = FOCAL * mix(1.3, 2.9, min(strength * 1.6, 1.0)) * torch.sqrt(loss)
        levels = [mirror, gaussian_blur(downsample(mirror, 2), 1.2, 3.0), gaussian_blur(downsample(mirror, 4), 2.6, 8.0), gaussian_blur(downsample(mirror, 8), 4.5, 15.0)]
        g = torch.log2((roughness / 3.0).clamp(min=1.0)).clamp(max=6.0) / 2.0
        reflection = 0.0
        ex, ey = camera.to_screen(FOCAL * rx / rz, eh)
        for k, img in enumerate(levels):
            weight = (1 - (g - k).abs()).clamp(min=0)
            e = 2.0 ** min(k, 3) if k else 1.0
            reflection = reflection + weight * sample_image(img, ex / e, ey / e, "border")
        above_frame = smoothstep_t(WATERLINE * 0.55, WATERLINE * 1.10, eh)
        reflection = reflection * (1 - 0.94 * above_frame) * (1 - 0.72 * below)
        fresnel = 0.02 + 0.98 * (1 - cosine) ** 3.6
        tone, light = p["tone"], p["light"]
        near = torch.exp(-((x / (520 + 0.9 * y)) ** 2))
        deep = mix(color(0.0010, 0.0052, 0.0072), color(0.0062, 0.0022, 0.0020), p["heat"])
        mud = mix(color(0.017, 0.010, 0.004), color(0.016, 0.0034, 0.0014), p["heat"])
        murk = p["silt"] * (0.45 + 0.40 * torch.tanh(1.3 * sample_noise(self.n1, dirx * Z * 0.030 + 0.004 * t, Z * 0.030 - 0.006 * t)))
        body = mix(deep, mud, murk.clamp(0, 0.8)) * (0.55 + 0.85 * near * light)
        crest = (height / (2.2 * self.rms_height + 0.02)).clamp(0, 1)
        translucent = crest**1.6 * (0.35 + 0.65 * (sz * 3.2).clamp(0, 1)) * smoothstep(0.15, 0.9, strength)
        body = body + tone * mix(color(0.030, 0.070, 0.070), color(0.050, 0.017, 0.006), p["heat"]) * translucent * light * (0.35 + near)
        water = body * (1 - fresnel) + reflection * fresnel
        if strength > 0.45:
            X = dirx * Z
            edge = curvature / self.rms_curvature
            fine = 1 - 1.5 * sample_noise(self.n3, X * 0.21 - 0.012 * t, Z * 0.21 + 0.010 * t).abs()
            thread = 1 - 1.3 * sample_noise(self.n3, X * 0.63 + 0.2, Z * 0.63 - 0.020 * t).abs()
            lace = fine.clamp(0, 1) ** 2 * (0.35 + 0.65 * thread.clamp(0, 1))
            foam = smoothstep_t(1.9, 4.6, edge) * (0.15 + 0.85 * lace) + 0.16 * lace * smoothstep_t(0.5, 2.6, edge)
            foam = (foam * smoothstep(0.45, 1.05, strength) * torch.exp(-((grazing / 1.0) ** 2))).clamp(0, 0.60)
            water = water * (1 - foam) + (tone * (0.055 + 0.26 * near * light) + horizon * 0.6) * foam
        veil = (1 - torch.exp(-((Z / mix(420, 170, min(strength, 1.0))) ** 1.3))) * mix(0.42, 0.80, min(strength, 1.0))
        return water * (1 - veil) + horizon * (0.65 + 0.35 * light) * veil
