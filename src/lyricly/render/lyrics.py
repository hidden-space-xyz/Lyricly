"""The words of the song: when they enter, what they do and how they leave."""

import json
import math

import torch
import torch.nn.functional as F

from ..animation import EFFECTS, ENTRANCES, EXITS
from ..animation.motion import Moment
from ..easing import mix, smoothstep
from ..errors import LyriclyError
from ..geometry import frame
from .core import color, DEVICE, read_png
from .word_looks import measure
from .word_shapes import NEUTRAL, WordShapes


class Lyrics:
    """The words of the song and their animation over time. They stay above the height ``floor`` of the frame."""

    def __init__(self, project, verses, fine_noise, soft_noise, floor):
        self.shapes = WordShapes(fine_noise, soft_noise, floor)
        self.verses = verses
        layout = json.loads(project.require(project.words / "layout.json", "words").read_text(encoding="utf-8"))
        if [len(v["words"]) for v in verses] != [len(row) for row in layout]:
            raise LyriclyError("the script has changed since its words were drawn; run 'lyricly words' again")
        for k, (v, d) in enumerate(zip(self.verses, layout)):
            last = k == len(self.verses) - 1
            following = math.inf if last else self.verses[k + 1]["start"]
            v["leave"] = following - 0.12 if following - v["end"] < 1.0 else v["end"] + 1.05
            v["intense"] = v["section"] in ("INTENSE", "VERY INTENSE")
            v["exit_duration"] = 1.5 if last else EXITS[v["exit"]].duration
            v["focus"] = next((p for p in v["words"] if p["effect"] == "focus"), None)
            for p, q in zip(v["words"], d):
                img = read_png(project.words / q["file"]).float()[None, None] / 255
                size = [max(2, round(z * q["scale"] * frame.density)) for z in img.shape[-2:]]
                p["img"] = F.interpolate(img, size, mode="bicubic", align_corners=False, antialias=True)[0].clamp(0, 1)
                p["height"], p["width"] = (z / frame.density for z in size)
                p.update(cx=q["cx"], y=q["y"], base=q["base"] * q["scale"], x_height=q["x_height"], unit=q["x_height"] / 46, pivot=0.62 * q["x_height"], tilt=q["tilt"], line=q["line"])
                p["seed"] = (p["start"] * 7.31) % 1
                p["measures"] = measure(p)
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

    def draw(self, t, heat):
        """Return the colour and the opacity of the words and of their reflection, or ``None`` when there are none.

        ``heat``, from 0 to 1, warms the colours of the words along with the scene.
        """
        layers, tones = None, self.tones(heat)
        for v in self.verses:
            if not v["start"] - 0.4 < t < v["leave"] + v["exit_duration"]:
                continue
            focus = 0.0 if v["focus"] is None else smoothstep(-0.05, 0.3, t - v["focus"]["start"])
            for p in v["words"]:
                s = max(0.0, (t - v["leave"] + p.get("lead", 0.0)) / v["exit_duration"])
                if s >= 1:
                    continue
                q, now = {**NEUTRAL, "color": tones[p["kind"]], "echoes": []}, Moment(t, p, v)
                effect = EFFECTS.get(p["effect"])
                enter = effect.entrance if effect and effect.entrance else ENTRANCES[v["entrance"]]
                e = enter(p, q, now)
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
                if effect:
                    effect(p, q, now)
                if s > 0:
                    q["alpha"] *= EXITS[v["exit"]](p, q, s)
                if v["invisible"] and p["half"] == 0:
                    vanish = smoothstep(0.05, 0.75, t - v["half_end"])
                    q["mirror_alpha"] = 1.0 / max(1 - 0.94 * vanish, 0.06)
                    q["alpha"] *= 1 - 0.94 * vanish
                if q["alpha"] < 0.004:
                    continue
                drawings = [(self.shapes.trace(p, {**q, "dx": q["dx"] + ex, "dy": q["dy"] + ey, "blur": q["blur"] + 1.2}, t), q["alpha"] * ea, q["alpha"] * ea) for ex, ey, ea in q["echoes"]]
                drawings.append((self.shapes.trace(p, q, t), q["alpha"], min(1.0, q["alpha"] * q["mirror_alpha"])))
                for drawing, alpha, mirror_alpha in drawings:
                    if drawing:
                        if layers is None:
                            layers = torch.zeros(2, 4, self.shapes.rows, frame.width, device=DEVICE)
                        self.shapes.paint(layers, drawing, alpha, mirror_alpha)
        return layers
