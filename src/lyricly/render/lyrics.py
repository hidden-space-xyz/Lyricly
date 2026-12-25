"""The words of the song: when they enter, what they do and how they leave."""

import json
import math

import torch
import torch.nn.functional as F

from ..errors import LyriclyError
from ..geometry import CX, frame
from .core import color, DEVICE, mix, read_png, smoothstep
from .word_shapes import NEUTRAL, WordShapes

EXIT_DURATIONS = {"dust": 0.50, "ash": 0.42, "glass": 0.42, "threads": 0.38, "water": 0.40, "hollow": 0.40}


def ease_out(u):
    """Cubic easing that starts fast and ends slowly."""
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


class Lyrics:
    """The words of the song and their animation over time."""

    def __init__(self, project, verses, fine_noise, soft_noise):
        self.shapes = WordShapes(fine_noise, soft_noise)
        self.verses = verses
        layout = json.loads(project.require(project.words / "layout.json", "words").read_text(encoding="utf-8"))
        if [len(v["words"]) for v in verses] != [len(row) for row in layout]:
            raise LyriclyError("the script has changed since its words were drawn; run 'lyricly words' again")
        for k, (v, d) in enumerate(zip(self.verses, layout)):
            last = k == len(self.verses) - 1
            following = math.inf if last else self.verses[k + 1]["start"]
            v["leave"] = following - 0.12 if following - v["end"] < 1.0 else v["end"] + 1.05
            v["intense"] = v["section"] in ("INTENSE", "VERY INTENSE")
            v["exit_duration"] = 1.5 if last else EXIT_DURATIONS.get(v["exit"], 0.30)
            v["focus"] = next((p for p in v["words"] if p["effect"] == "focus"), None)
            for p, q in zip(v["words"], d):
                img = read_png(project.words / q["file"]).float()[None, None] / 255
                size = [max(2, round(z * q["scale"] * frame.density)) for z in img.shape[-2:]]
                p["img"] = F.interpolate(img, size, mode="bicubic", align_corners=False, antialias=True)[0].clamp(0, 1)
                p["height"], p["width"] = (z / frame.density for z in size)
                p.update(cx=q["cx"], y=q["y"], base=q["base"] * q["scale"], x_height=q["x_height"], unit=q["x_height"] / 46, pivot=0.62 * q["x_height"], tilt=q["tilt"], line=q["line"])
                p["seed"] = (p["start"] * 7.31) % 1
            v["half_end"] = max(p["end"] for p in v["words"] if p["half"] == 0)
            v["rows"] = {r: min(p["start"] for p in v["words"] if p["line"] == r) for r in {p["line"] for p in v["words"]}}
        for v, w in zip(self.verses, self.verses[1:]):
            floor_y = max(p["y"] + 0.45 * p["x_height"] for p in w["words"] if p["line"] == 0)
            for p in v["words"]:
                blocks = p["y"] - 1.25 * p["x_height"] < floor_y
                p["lead"] = min(0.36, max(0.0, v["leave"] + 0.12 - p["end"])) if blocks else 0.27 * (1 - p["line"])

    def find(self, effect):
        """Return the words that carry an effect."""
        return [p for v in self.verses for p in v["words"] if p["effect"] == effect]

    def tones(self, heat):
        """Colours of each kind of word."""
        return {
            "base": color(0.88, 0.85, 0.78),
            "script": color(1.0, 0.86, 0.60),
            "accent": mix(color(1.0, 0.58, 0.22), color(1.1, 0.36, 0.09), heat),
            "shout": mix(color(1.0, 0.93, 0.82), color(1.15, 0.62, 0.30), heat),
            "ice": color(0.42, 0.80, 1.05),
        }

    def entry_state(self, p, v, t, q):
        """Apply the entrance of a verse to the state ``q`` of a word and return its opacity."""
        kind, r = v["entrance"], p["line"]
        side = -1 if list(sorted(v["rows"])).index(r) % 2 == 0 else 1
        s = p["seed"]
        if p["effect"] == "gather":
            u = min(1.0, max(0.0, (t - p["start"] + 0.55) / 0.75))
            q["dust"] = 0.92 * (1 - u) ** 1.3
            return min(1.0, u * 6)
        begin = v["start"] if p["effect"] == "early" else p["start"]
        glow_start = begin
        if kind in ("phrase", "charge"):
            begin = v["rows"][r]
        d = t - begin
        if kind == "write":
            if p["kind"] == "shout":
                return self.pop_in(q, d + 0.06, 0.18, 1.18)
            q["write"] = (d + 0.07) / min(0.52, max(0.16, 0.85 * (p["end"] - p["start"])))
            return ease_out((d + 0.07) / 0.10)
        if kind == "mist":
            u = ease_out((d + 0.14) / 0.46)
            q["blur"] += 11 * (1 - u)
            q["dy"] -= 12 * (1 - u)
            return min(1.0, max(0.0, (d + 0.14) / 0.28))
        if kind == "phrase":
            u = ease_out((d + 0.12) / 0.40)
            q["blur"] += 5 * (1 - u)
            q["light"] *= mix(0.50, 1.0, smoothstep(-0.06, 0.12, t - glow_start))
            return u
        if kind == "emerge":
            u = ease_out((d + 0.16) / 0.50)
            q["dy"] += (62 - 16 * r) * (1 - u)
            q["blur"] += 3 * (1 - u)
            return min(1.0, max(0.0, (d + 0.16) / 0.22))
        if kind == "pop":
            return self.pop_in(q, d + 0.06, 0.17, 0.90)
        if kind == "slide":
            u = ease_out((d + 0.10) / 0.30)
            q["dx"] += side * 78 * (1 - u)
            q["blur_x"] += 13 * (1 - u)
            return min(1.0, max(0.0, (d + 0.10) / 0.16))
        if kind == "slam":
            q["rot"] += (s - 0.5) * 9 * (1 - ease_out((d + 0.05) / 0.12))
            self.impact(q, d - 0.05, 4.0, s)
            return self.pop_in(q, d + 0.05, 0.11, 1.85, 5.0)
        if kind == "charge":
            q["light"] *= mix(0.58, 1.0, smoothstep(-0.05, 0.07, t - glow_start))
            center = p["cx"] - CX
            e = 1 - min(1.0, max(0.0, (d + 0.06) / 0.13)) ** 2
            q["dx"] += center * 0.55 * e
            self.impact(q, d - 0.07, 5.0, 0.3 + 0.4 * r)
            return self.pop_in(q, d + 0.06, 0.13, 1.55, 6.0)
        if kind == "gust":
            u = ease_out((d + 0.09) / 0.24)
            q["dx"] -= 230 * (1 - u)
            q["dy"] += (s - 0.5) * 46 * (1 - u)
            q["blur_x"] += 30 * (1 - u)
            q["skew"] += 0.42 * (1 - u) - 0.16 * math.exp(-max(d - 0.10, 0) * 7) * math.sin(max(d - 0.10, 0) * 21)
            return min(1.0, max(0.0, (d + 0.09) / 0.11))
        if kind == "erupt":
            u = min(1.0, max(0.0, (d + 0.07) / 0.17))
            q["dy"] += 190 * (1 - u) ** 2 - 16 * math.sin(math.pi * min(1.0, max(0.0, (d - 0.07) / 0.20)))
            q["rot"] += (s - 0.5) * 16 * (1 - u)
            q["blur"] += 6 * (1 - u)
            self.impact(q, d - 0.10, 4.0, s)
            return min(1.0, max(0.0, (d + 0.07) / 0.09))
        raise LyriclyError(f"unknown entrance: {kind}")

    def pop_in(self, q, d, duration, initial, blur=0.0):
        """Scale a word from ``initial`` to its size."""
        u = min(1.0, max(0.0, d / duration))
        e = u * u if initial > 1.3 else ease_out(u)
        q["sx"] *= mix(initial, 1.0, e)
        q["sy"] *= mix(initial, 1.0, e)
        q["blur"] += blur * (1 - e)
        return min(1.0, max(0.0, d / (duration * 0.6)))

    def impact(self, q, d, strength, s):
        """Shake a word after a blow."""
        if d > 0:
            a = strength * math.exp(-d * 11)
            q["dx"] += a * math.sin(d * 88 + s * 6)
            q["dy"] += a * math.cos(d * 74 + s * 9)

    def exit_state(self, p, v, s, q):
        """Apply the exit of a verse to the state ``q`` of a word and return its opacity."""
        mode = v["exit"]
        if mode == "wind":
            q["dx"] += (120 + 90 * p["seed"]) * s**2
            q["dy"] -= 22 * p["seed"] * s**2
            q["blur_x"] += 7 * s
            q["blur"] += 2.5 * s
            q["skew"] -= 0.30 * s
            return (1 - smoothstep(0.0, 1.0, s)) * (1 - smoothstep(0.0, 0.75, s))
        if mode == "fall":
            q["dy"] += 34 * s * s
            q["blur"] += 6 * s
            return 1 - smoothstep(0.0, 1.0, s)
        if mode == "dust":
            q["dust"] = max(q["dust"], s)
            return 1 - smoothstep(0.75, 1.0, s)
        if mode == "ash":
            q["burn"] = max(q["burn"], 1.05 * s)
            q["dy"] -= 20 * s * s
            return 1 - smoothstep(0.70, 1.0, s)
        if mode == "glass":
            q["shards"] += 1.8 * ease_out(s)
            return 1 - smoothstep(0.35, 1.0, s)
        if mode == "threads":
            q["threads"] = max(q["threads"], s)
            return 1 - smoothstep(0.35, 1.0, s)
        if mode == "water":
            q["ripple"] += p["unit"] * 17 * s
            q["dy"] += 30 * s * s
            q["blur"] += 6 * s
            return 1 - smoothstep(0.15, 1.0, s)
        if mode == "hollow":
            q["hollow"] = max(q["hollow"], smoothstep(0.0, 0.60, s))
            return 1 - smoothstep(0.45, 1.0, s)
        q["dy"] -= 16 * s * s
        q["blur"] += 10 * s
        return 1 - smoothstep(0.0, 1.0, s)

    def effect(self, p, v, t, q):
        """Apply the effect of a word to its state ``q``."""
        e = p["effect"]
        if e is None:
            return
        after, since = t - min(p["end"], max(p["start"] + 0.16, v["leave"] - 0.62)), t - p["start"]
        s, z = p["seed"], p["unit"]
        if e == "evaporate":
            u = smoothstep(0.05, 0.95, after)
            q["blur"] += 15 * u
            q["alpha"] *= 1 - 0.93 * u
            q["dy"] -= 26 * u
            q["sx"] *= 1 + 0.10 * u
        elif e == "drip":
            q["drip"] = smoothstep(-0.1, 1.5, after)
        elif e == "tremble":
            f = 1.0 if v["intense"] else 0.6
            a = f * mix(1.0, 0.45, smoothstep(0.3, 1.4, after))
            q["dx"] += a * 4 * math.sin(t * 47 + s * 9)
            q["dy"] += a * 3 * math.sin(t * 59 + s * 5)
            q["rot"] += a * 1.6 * math.sin(t * 47 + s)
        elif e == "double":
            u = smoothstep(0.0, 0.35, since) * (1 - 0.6 * smoothstep(0.9, 2.0, after))
            b = z * (13 + 6 * math.sin(t * 2.3))
            q["echoes"] += [(b * u, 5 * u, 0.42), (-b * u, -4 * u, 0.42)]
            q["alpha"] *= 1 - 0.35 * u
        elif e == "flicker":
            n = math.sin(t * 9.1 + s) + math.sin(t * 14.3)
            q["alpha"] *= mix(1.0, 0.12 if n < -0.35 else 0.95, smoothstep(0.0, 0.25, after + 0.25))
        elif e == "drop":
            u = min(max(since + 0.05, 0) / 0.17, 1.0)
            q["dy"] += -95 * (1 - u * u)
            hit = max(0.0, since - 0.12)
            if hit > 0:
                q["dy"] += 13 * (1 - math.exp(-hit * 14)) + 7 * math.exp(-hit * 9) * math.sin(hit * 42)
                q["rot"] += 2.6 * (1 - math.exp(-hit * 9))
        elif e == "approach":
            u = ease_out((since + 0.05) / 0.40)
            q["sx"] *= mix(0.30, 1.0, u)
            q["sy"] *= mix(0.30, 1.0, u)
            q["blur"] += 2.5 * (1 - u)
        elif e == "recede":
            u = smoothstep(0.0, 0.75, after)
            q["sx"] *= mix(1.0, 0.36, u)
            q["sy"] *= mix(1.0, 0.36, u)
            q["dy"] -= 22 * u
            q["blur"] += 2.0 * u
            q["alpha"] *= 1 - 0.55 * u
        elif e == "split":
            q["cut"] = 12 * z * ease_out((after + 0.05) / 0.3)
        elif e == "shatter":
            q["shards"] = 0.30 * ease_out((after + 0.05) / 0.16) + 1.55 * max(0.0, after - 0.24) ** 1.15
            q["alpha"] *= 1 - smoothstep(0.62, 1.25, after)
        elif e == "dazzle":
            q["blur"] += 11 * smoothstep(-0.25, 0.75, after)
        elif e == "lift":
            u = ease_out((after + 0.1) / 0.7)
            q["dy"] -= 20 * u
            q["rot"] -= 4.0 * u
            q["wave"] = 5.0 * z * u * (0.35 + 0.65 * math.exp(-max(after, 0) * 1.4))
        elif e == "bend":
            u = ease_out((since - 0.1) / 0.7)
            q["rot"] += 9 * u + 1.2 * math.sin(since * 9) * math.exp(-since * 1.6)
            q["dy"] += 17 * u
        elif e == "blackout":
            q["alpha"] *= 1 - 0.55 * smoothstep(0.25, 0.60, after)
        elif e == "burn":
            q["burn"] = smoothstep(-0.05, 0.85, after)
        elif e == "stain":
            q["stain"] = smoothstep(-0.05, 0.75, after)
        elif e == "push":
            q["dx"] += 62 * smoothstep(0.02, 0.6, t - self.push_end)
            q["rot"] += 2.0 * smoothstep(0.02, 0.6, t - self.push_end)
        elif e == "fall":
            u = max(0.0, after - 0.02)
            q["dy"] += 620 * u * u
            q["rot"] += 34 * u
        elif e == "squeeze":
            u = ease_out((after + 0.15) / 0.3)
            q["sx"] *= 1 - 0.26 * u
            q["sy"] *= 1 + 0.07 * u
            q["dx"] += 2.2 * u * math.sin(t * 66)
        elif e == "echo":
            u = ease_out(since / 0.8)
            q["echoes"] += [(0, -44 * u, 0.34), (0, -84 * u, 0.17), (0, -120 * u, 0.08)]
        elif e == "clear":
            u = ease_out((since + 0.05) / 1.0)
            q["blur"] += 15 * (1 - u)
        elif e == "sink":
            u = smoothstep(0.05, 1.0, after + 0.2)
            q["dy"] += 58 * u
            q["rot"] += 5 * u
            q["alpha"] *= 1 - 0.12 * u
        elif e == "unmirror":
            q["mirror_alpha"] *= 1 - 0.97 * smoothstep(0.3, 1.5, after)
        elif e == "ripple":
            q["ripple"] += 4.2 * z * smoothstep(-0.15, 0.45, since)
        elif e == "wave":
            q["wave"] = 4.2 * z * smoothstep(0.0, 0.40, since)
        elif e == "shine":
            u = (after + 0.12) / 0.80
            q["shine"] = -0.35 + 1.75 * min(max(u, 0.0), 1.0) if u > 0 else None
        elif e == "hollow":
            q["hollow"] = smoothstep(-0.02, 0.70, after)
        elif e == "engrave":
            q["hollow"] = 1 - smoothstep(0.02, 0.32, since)
        elif e == "dust":
            q["dust"] = min(1.0, max(0.0, (after + 0.02) / 1.15))
        elif e == "threads":
            q["threads"] = 0.80 * smoothstep(0.0, 1.0, after)
        elif e == "resist":
            q["threads"] = 0.62 * smoothstep(0.0, 0.32, after) * (1 - smoothstep(0.42, 0.66, after))
        elif e == "grow":
            u = ease_out((after + 0.20) / 0.6)
            growth = min(0.11, 24 / p["width"])
            q["sx"] *= 1 + growth * u
            q["sy"] *= 1 + growth * u
        elif e == "shrink":
            u = ease_out((after + 0.05) / 0.45)
            q["sx"] *= 1 - 0.36 * u
            q["sy"] *= 1 - 0.36 * u
            q["dx"] += 1.5 * u * math.sin(t * 61)
        elif e == "hide":
            q["hide"] = smoothstep(0.0, 0.55, after)
        elif e == "heartbeat":
            d = max(since, 0.0) % 0.80
            u = (math.exp(-(((d - 0.09) / 0.055) ** 2)) + 0.62 * math.exp(-(((d - 0.29) / 0.065) ** 2))) * smoothstep(0.0, 0.1, since)
            q["sx"] *= 1 + 0.11 * u
            q["sy"] *= 1 + 0.11 * u
            q["light"] *= 1 + 0.40 * u
        elif e == "claw":
            q["claw"] = min(1.0, max(0.0, (after + 0.14) / 0.22))
            q["wound"] = math.exp(-max(after, 0.0) * 2.0)
            self.impact(q, after + 0.08, 5.0, s)
        elif e == "flip":
            q["turn"] = ("y", 2 * math.pi * smoothstep(-0.08, 0.72, after))
        elif e == "spin":
            q["turn"] = ("x", 2 * math.pi * smoothstep(-0.14, 0.36, after))
        elif e == "coin":
            q["turn"] = ("x", 6 * math.pi * ease_out((after + 0.12) / 0.95))
        elif e == "freeze":
            q["freeze"] = smoothstep(-0.25, 0.55, after)
        elif e == "strike":
            q["strike"] = ease_out((after + 0.04) / 0.34)
        elif e == "open":
            q["open"] = 1.02 * smoothstep(0.02, 0.60, after)
        elif e == "smear":
            q["smear"] = smoothstep(-0.05, 0.60, after)
        elif e == "ember":
            q["ember"] = smoothstep(-0.10, 0.50, after)
        elif e == "crack":
            q["crack"] = ease_out((after + 0.08) / 0.40)
        elif e == "bars":
            q["bars"] = ease_out((after + 0.10) / 0.38)

    def paint(self, layer, area, a, c):
        """Composite a word over a layer."""
        col, alpha = layer
        region = col[(slice(None),) + area]
        region.mul_(1 - a).add_(c * a)
        z = alpha[area]
        z.copy_(1 - (1 - z) * (1 - a))

    def draw(self, t, heat):
        """Return the layers with the words and with their reflection."""
        size = frame.waterline, frame.width
        above, below = ((torch.zeros(3, *size, device=DEVICE), torch.zeros(size, device=DEVICE)) for _ in range(2))
        tones = self.tones(heat)
        for v in self.verses:
            if not v["start"] - 0.4 < t < v["leave"] + v["exit_duration"]:
                continue
            focus = 0.0 if v["focus"] is None else smoothstep(-0.05, 0.3, t - v["focus"]["start"])
            self.push_end = max((p["end"] for p in v["words"] if p["effect"] == "push"), default=0)
            for p in v["words"]:
                s = max(0.0, (t - v["leave"] + p.get("lead", 0.0)) / v["exit_duration"])
                if s >= 1:
                    continue
                q = {**NEUTRAL, "color": tones[p["kind"]], "echoes": []}
                e = self.entry_state(p, v, t, q)
                if e <= 0:
                    continue
                q["alpha"] = e
                if p["kind"] == "base":
                    q["light"] *= mix(1.0, 0.86, smoothstep(0.05, 0.6, t - p["end"]))
                if not v["intense"]:
                    q["dy"] += 1.8 * math.sin(t * 0.9 + p["cx"] * 0.0035)
                if focus and p is not v["focus"]:
                    q["blur"] += 4.5 * focus
                    q["alpha"] *= 1 - 0.42 * focus
                self.effect(p, v, t, q)
                if s > 0:
                    q["alpha"] *= self.exit_state(p, v, s, q)
                if v["invisible"] and p["half"] == 0:
                    vanish = smoothstep(0.05, 0.75, t - v["half_end"])
                    q["mirror_alpha"] = 1.0 / max(1 - 0.94 * vanish, 0.06)
                    q["alpha"] *= 1 - 0.94 * vanish
                if q["alpha"] < 0.004:
                    continue
                for ex, ey, ea in q["echoes"]:
                    r = self.shapes.trace(p, {**q, "dx": q["dx"] + ex, "dy": q["dy"] + ey, "blur": q["blur"] + 1.2}, t)
                    if r:
                        self.paint(above, r[0], r[1] * q["alpha"] * ea, r[2])
                        self.paint(below, r[0], r[1] * q["alpha"] * ea, r[2])
                r = self.shapes.trace(p, q, t)
                if r:
                    self.paint(above, r[0], r[1] * q["alpha"], r[2])
                    self.paint(below, r[0], r[1] * min(1.0, q["alpha"] * q["mirror_alpha"]), r[2])
        return above, below
