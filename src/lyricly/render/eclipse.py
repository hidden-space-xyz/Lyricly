"""The eclipsed sun: corona, flames, chromosphere and prominences."""

import math

import torch

from ..geometry import DISC_RADIUS
from .core import color, DEVICE, mix, sample_noise, smoothstep, smoothstep_t


class Eclipse:
    """A black disc resting on the horizon, surrounded by light that turns into fire."""

    def __init__(self, n1, n2, n3):
        self.n1, self.n2, self.n3 = n1, n2, n3
        g = torch.Generator().manual_seed(12)
        r = torch.rand(15, 5, generator=g)
        self.petals = []
        for k in range(15):
            self.petals.append(
                dict(a=(k + 0.15 + 0.7 * r[k, 0].item()) / 15, width=0.034 + 0.046 * r[k, 1].item() ** 1.5, length=0.14 + 0.20 * r[k, 2].item() ** 1.4,
                     strength=0.62 + 0.38 * r[k, 3].item(), phase=r[k, 4].item() * 6.28)
            )
        self.petal_angle, self.petal_width, self.petal_length, self.petal_strength, self.petal_phase = (color(*(q[c] for q in self.petals)) for c in ("a", "width", "length", "strength", "phase"))
        self.strands = [color(*c) for c in ((1.35, 3.7, 8.9), (0.1, 0.4, 0.7), (0.055, 0.085, 0.120), (0.020, 0.034, 0.050), (0.0, 0.2, 0.5), (0.50, 0.36, 0.26))]
        self.plasma = [color(*c) for c in ((2.6, 6.4, 15.0), (0.045, 0.070, 0.0), (0.0, 0.0, 0.090), (0.62, 1.25, 2.5), (0.115, 0.205, 0.36), (0.040, 0.050, 0.0), (0.60, 0.44, 0.30))]
        r = torch.rand(14, 6, generator=g)
        self.arches = [
            dict(a=0.03 + 0.94 * r[k, 0].item(), half_width=0.010 + 0.022 * r[k, 1].item(), height=0.020 + 0.075 * r[k, 2].item() ** 1.4, phase=r[k, 3].item() * 6.28,
                 pace=0.09 + 0.10 * r[k, 4].item(), threshold=r[k, 5].item())
            for k in range(14)
        ]

    def polar(self, x, h, zoom):
        """Distance to the centre, in disc radii, and angle, in half turns."""
        r = torch.sqrt(x**2 + h**2)
        return r / (DISC_RADIUS * zoom), torch.atan2(h, x) / math.pi

    def corona(self, t, x, h, p):
        """Return the light of the corona, the mask of the moon and the polar coordinates."""
        rho, ang = self.polar(x, h, p["zoom"])
        fire, hit = p["fire"], p["hit"]
        f1 = min(fire, 1.0)
        beat = 1 + 0.010 * hit
        rho = rho / beat
        e = (rho - 1).clamp(min=0)
        bend = sample_noise(self.n1, ang * 0.55 + 0.004 * t, torch.full_like(ang, 0.23 + 0.0011 * t))
        a = ang + bend * 0.055 * e + p["wind"] * 0.035 * e**1.3 * f1
        flow = p["flow"]
        le = torch.log(1 + 5 * e)
        ku, du, kv, fv, dv, weight = self.strands
        strand = (sample_noise(self.n3, a * ku + du, le * kv - flow * fv + dv) * weight).sum(0)
        sharp = 0.30 + 0.70 * torch.exp(-e / mix(0.17, 0.45, f1))
        fiber = (1 + (0.62 + 0.16 * f1) * strand * sharp).clamp(min=0.04)
        z = (a - self.petal_angle) * (1 / (0.42 + 0.72 / (1 + 3.4 * e))) / self.petal_width
        life = 1 + 0.22 * torch.sin(t * 0.13 + self.petal_phase)
        petal = (torch.exp(-(z**2) - e / (self.petal_length * (1 + 0.40 * f1 + 0.25 * hit))) * (self.petal_strength * life)).sum(0)
        inner = 1.75 * torch.exp(-e / 0.017) + 0.46 * torch.exp(-e / 0.060)
        far = 0.066 * torch.exp(-e / 0.24) + 0.0045 * torch.exp(-e / 0.62)
        body = inner * (0.55 + 0.45 * fiber) + (0.40 * petal * (0.75 + 0.35 * f1) + far * 1.5) * fiber
        if fire > 0.02:
            q1 = sample_noise(self.n2, a * 2.3, e * 0.75 - flow * 0.11)
            q2 = sample_noise(self.n1, a * 3.1 + 0.5, e * 0.9 - flow * 0.15)
            tongue = sample_noise(self.n1, a * 1.15 + 0.013 * t, torch.full_like(ang, 0.61 + 0.019 * t))
            ku, u1, u2, kv, fv, v2, weight = self.plasma
            plasma = (sample_noise(self.n3, a * ku + q1 * u1 + q2 * u2, e * kv - flow * fv + q2 * v2) * weight).sum(0)
            reach = (0.040 + 0.120 * fire) * (0.72 + 0.36 * smoothstep_t(-1.0, 1.7, tongue)) * (1 + 0.30 * hit)
            flame = torch.exp(-((e / reach) ** 1.25)) * torch.exp(0.80 * plasma.clamp(max=1.5) - 0.20)
            body = body + flame * 1.05 * f1
        limb = smoothstep_t(0.9985, 1.0012, rho)
        body = body * limb
        cold = color(0.80, 0.93, 1.06)
        mauve = color(1.05, 0.80, 0.98)
        c = p["heat"]
        bright = mix(cold, mauve, smoothstep(0.0, 0.40, c)) if c < 0.40 else mix(mauve, color(1.35, 0.80, 0.36), smoothstep(0.40, 0.78, c))
        deep = mix(color(0.50, 0.78, 1.10), color(0.98, 0.46, 0.92), smoothstep(0.0, 0.40, c)) if c < 0.40 else mix(color(0.98, 0.46, 0.92), color(1.25, 0.24, 0.035), smoothstep(0.40, 0.78, c))
        bright = mix(bright, color(1.45, 0.62, 0.22), p["fury"])
        deep = mix(deep, color(1.20, 0.085, 0.020), p["fury"])
        temper = (body / (body + 0.55)) ** 1.35
        img = body * mix(deep, bright, temper)
        rim = torch.exp(-(((rho - 1.0022) / 0.0016) ** 2)) * (0.55 + 0.45 * torch.tanh(1.8 * sample_noise(self.n1, ang * 1.7, torch.full_like(ang, 0.4 + 0.004 * t))))
        img = img + color(1.5, 0.26, 0.24) * rim * (0.75 + 1.6 * f1)
        img = img + self.prominences(t, rho, ang, p)
        return img * p["light"], smoothstep_t(1.0006, 0.9985, rho), rho, ang

    def prominences(self, t, rho, ang, p):
        """Draw the loops of plasma that rise from the edge of the disc."""
        fire = min(p["fire"], 1.3)
        img = torch.zeros_like(rho)
        arches = []
        for q in self.arches:
            if q["threshold"] > 0.42 + 0.58 * fire:
                continue
            life = 0.5 + 0.5 * math.sin(t * q["pace"] + q["phase"])
            height = q["height"] * (0.30 + 0.70 * life) * (0.55 + 1.15 * fire) * (1 + 0.10 * p["hit"])
            arches.append((q["a"], q["half_width"] * (0.8 + 0.5 * fire), height, 0.35 + 0.65 * life))
        peak = 1 + 1.9 * max((q[2] for q in arches), default=0.0)
        index = ((rho > 0.998) & (rho < peak)).view(-1).nonzero()[:, 0]
        if len(arches) and len(index):
            r, a = rho.view(-1)[index], ang.view(-1)[index]
            center, half_width, height, life = torch.tensor(arches, device=DEVICE, dtype=torch.float32).T
            k, s = ((a - center[:, None]).abs() < 1.5 * half_width[:, None] + 0.015).nonzero().unbind(1)
            noise = sample_noise(self.n3, (a * 5.0 + 0.012 * t)[None], (r * 3.2 - p["flow"] * 0.10)[None])[0]
            fine = sample_noise(self.n3, (a * 21.0)[None], (r * 9.0 - p["flow"] * 0.35)[None])[0]
            u = (a[s] - center[k] - 0.0035 * noise[s]) / half_width[k]
            w = ((r[s] - 1) / height[k] + 0.10 * noise[s]).clamp(min=0)
            f = torch.sqrt(u**2 + w**2)
            strands = 0.0
            for radius, thickness, strength in ((1.0, 0.045, 1.0), (0.84, 0.035, 0.7), (0.69, 0.05, 0.5), (1.13, 0.03, 0.4)):
                strands = strands + strength * torch.exp(-(((f - radius) / thickness) ** 2))
            total = torch.zeros_like(r).index_add_(0, s, strands * torch.exp(-0.5 * w**2) * life[k])
            img.view(-1)[index] = total * (0.55 + 0.45 * torch.tanh(1.6 * fine)).clamp(min=0)
        tone = mix(color(1.6, 0.30, 0.30), color(2.2, 0.62, 0.12), smoothstep(0.4, 0.8, p["heat"]))
        return img * tone * (0.45 + 1.0 * min(fire, 1.0))
