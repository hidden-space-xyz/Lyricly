"""The title of the song, written in the sky with the dust of a shooting star."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry import FOCAL, frame
from ..text.masks import draw_title
from .core import DEVICE, direction, downsample, gaussian_blur, upsample
from .kernels import load

HEIGHT = 340
MAX_X_HEIGHT = 130
CENTER = 400
GRAINS = 16000
SETTLE = 2.3
LEAVE = 3.0
FULL_TIME = 8.1


class Title:
    """Letters of light that stay still in the sky while the camera moves.

    The dust that the shooting star ``star`` leaves behind falls and settles into the letters, which shine until the
    wind carries them away; nothing is left at ``end`` seconds. The title is laid out in the frame as the camera sees
    it halfway, when its centre is at the height ``CENTER``, and ``width_at`` tells how wide it can be with the tilt
    that the camera has then.
    """

    def __init__(self, text, star, end, tilt_at, horizon, width_at, n1, n3):
        self.n1, self.n3 = n1, n3
        self.start, self.end = star[0], end
        self.pace = min(1.0, max(0.1, (end - self.start) / FULL_TIME))
        self.written = self.start + 0.8 * star[5] + SETTLE * self.pace
        self.leave = max(end - LEAVE * self.pace, self.start)
        self.tilt = tilt_at((self.written + self.leave) / 2)
        self.carry = math.copysign(1.0, star[3] - star[1])
        image, scale = draw_title(text, width_at(self.tilt), HEIGHT, MAX_X_HEIGHT)
        size = [max(2, round(z * scale * frame.density)) for z in (image.height, image.width)]
        ink = torch.from_numpy(np.array(image)).to(DEVICE).float()[None, None] / 255
        self.ink = F.interpolate(ink, size, mode="bicubic", align_corners=False, antialias=True)[0, 0].clamp(0, 1).contiguous()
        self.height, self.width = (z / frame.density for z in size)
        self.top = horizon - CENTER + self.height / 2
        self.scatter_grains(*self.trace(star, tilt_at))
        self.letters, self.dust = load("title", "letters", "dust", HORIZON=horizon)

    def trace(self, star, tilt_at):
        """Path of the shooting star over the plane of the title, from left to right, and when it passes by each point."""
        t0, x0, h0, x1, h1, duration, _ = star
        origin, target = np.array(direction(x0, h0, tilt_at(t0))), np.array(direction(x1, h1, tilt_at(t0 + duration)))
        arc, u = math.acos(float(origin @ target)), np.linspace(0, 1, 256)
        path = (np.outer(np.sin((1 - u) * arc), origin) + np.outer(np.sin(u * arc), target)) / math.sin(arc)
        level = np.arctan2(path[:, 1], path[:, 2]) - self.tilt
        x = FOCAL * path[:, 0] / np.hypot(path[:, 1], path[:, 2]) / np.cos(level)
        order = np.argsort(x)
        return x[order], FOCAL * np.tan(level)[order], (t0 + u * duration)[order]

    def scatter_grains(self, path_x, path_y, times):
        """Choose the points of ink where the dust settles, and where and when the star drops each grain."""
        g = torch.Generator().manual_seed(17)
        ys, xs = (self.ink > 0.5).nonzero().cpu().unbind(1)
        k = torch.randint(len(xs), (GRAINS,), generator=g)
        r = torch.rand(8, GRAINS, generator=g).numpy()
        x = (xs[k].numpy() + r[0]) / frame.density - self.width / 2
        y = self.top - (ys[k].numpy() + r[1]) / frame.density
        source = x + 60 * (r[2] - 0.5)
        released = np.interp(source, path_x, times) + 0.35 * self.pace * r[3]
        grains = np.stack((x, y, source, np.interp(source, path_x, path_y) + 14 * (r[2] - 0.5), released - self.start, *r[4:]))
        self.grains = torch.from_numpy(grains.astype(np.float32)).to(DEVICE)
        self.share = min(len(xs) / GRAINS / frame.density**2, 2.6)
        self.first, self.last = (float(np.interp(side * self.width / 2, path_x, times)) + 0.17 * self.pace - self.start for side in (-1, 1))

    def draw(self, t, m, tone):
        """Return the light of the title above the horizon of the camera ``m``, or ``None`` when it is not there."""
        if not self.start < t < self.end:
            return None
        size, turn, since = (m.height, frame.width), self.tilt - m.angle, float(t - self.start)
        leaving = 2.08 * max(0.0, (t - self.leave) / (self.end - self.leave)) - 0.06
        begin, finish = self.written - 0.2, self.leave + 0.4 * self.pace
        gleam = 1.5 * (t - begin) / max(finish - begin, 0.1) - 0.25
        letters, canvas = torch.empty(3, *size, device=DEVICE), torch.zeros(3, *size, device=DEVICE)
        self.letters(
            *size, letters, self.ink, *self.ink.shape, self.n1, self.n3, *size, since, turn, -self.width / 2, self.top, self.width,
            self.first, self.last, self.pace, leaving, gleam,
        )
        self.dust.scatter(GRAINS, canvas, self.grains, self.n1, self.n3, GRAINS, *size, since, turn, self.width, self.carry, self.pace, leaving, self.share)
        aura = upsample(gaussian_blur(downsample(letters, 4), 20, 20, density=frame.density / 4), *size)
        return letters + aura * (0.06 + 0.30 * tone) + gaussian_blur(canvas, 0.6, 0.6) + gaussian_blur(canvas, 2.2, 2.2) * 0.45
