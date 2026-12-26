"""The words of the song: when they enter, what they do and how they leave."""

import json
import math

import torch
import torch.nn.functional as F

from ..animation import EFFECTS, ENTRANCES, EXITS
from ..animation.motion import impact, Moment
from ..animation.tempo import leave_together, PACE, schedule_exits
from ..easing import mix, smoothstep
from ..errors import LyriclyError
from ..geometry import frame
from .core import color, DEVICE, read_png
from .word_looks import measure
from .word_shapes import NEUTRAL, WordShapes


def room_below(p, words):
    """Distance from the line of a word to the ink of the rows that run under it, or infinity when there are none."""
    under = (w for w in words if w["y"] > p["y"] and abs(w["cx"] - p["cx"]) < (w["width"] + p["width"]) / 2)
    return min((w["y"] - w["base"] + float(w["img"][0].amax(1).gt(0.15).nonzero()[0]) / frame.density for w in under), default=math.inf) - p["y"]


class Lyrics:
    """The words of the song and their animation over time. They stay above the height ``floor`` of the frame."""

    def __init__(self, project, verses, fine_noise, soft_noise, floor):
        self.shapes = WordShapes(fine_noise, soft_noise, floor)
        self.verses = verses
        layout = json.loads(project.require(project.words / "layout.json", "words").read_text(encoding="utf-8"))
        if [len(v["words"]) for v in verses] != [len(row) for row in layout]:
            raise LyriclyError("the script has changed since its words were drawn; run 'lyricly words' again")
        for k, (v, d) in enumerate(zip(self.verses, layout)):
            following = self.verses[k + 1]["start"] if k + 1 < len(self.verses) else math.inf
            v["leave"] = following - 0.12 if following - v["end"] < 1.0 else v["end"] + 1.05
            v["intense"] = v["section"] in ("INTENSE", "VERY INTENSE")
            v["calm"] = project.calm
            v["focus"] = next((p for p in v["words"] if p["effect"] == "focus"), None)
            for p, q in zip(v["words"], d):
                img = read_png(project.words / q["file"]).float()[None, None] / 255
                size = [max(2, round(z * q["scale"] * frame.density)) for z in img.shape[-2:]]
                p["img"] = F.interpolate(img, size, mode="bicubic", align_corners=False, antialias=True)[0].clamp(0, 1)
                p["height"], p["width"] = (z / frame.density for z in size)
                p.update(cx=q["cx"], y=q["y"], base=q["base"] * q["scale"], x_height=q["x_height"], unit=q["x_height"] / 46, pivot=0.62 * q["x_height"], tilt=q["tilt"], line=q["line"])
                p["seed"] = (p["start"] * 7.31) % 1
                p["measures"] = measure(p)
                p["exit"] = v["exits"][p["half"]]
                p["linger"] = max(EFFECTS[p["effect"]].linger, project.linger) if p["effect"] else 0.0
            v["half_end"] = max(p["end"] for p in v["words"] if p["half"] == 0)
            v["rows"] = {r: min(p["start"] for p in v["words"] if p["line"] == r) for r in sorted({p["line"] for p in v["words"]})}
            for p in v["words"]:
                p["side"] = -1 if list(v["rows"]).index(p["line"]) % 2 == 0 else 1
                p["room"] = room_below(p, v["words"])
        for v, following in zip(self.verses, [*self.verses[1:], None]):
            (leave_together if project.calm else schedule_exits)(v, following)
            v["gone"] = max(p["exit_start"] + p["exit_duration"] for p in v["words"])

    def find(self, effect):
        """Return the words that carry an effect."""
        return [p for v in self.verses for p in v["words"] if p["effect"] == effect]

    def tones(self, heat):
        """Colours of each kind of word, and the ones that an effect can ask for with ``tone``."""
        return {
            "base": color(0.88, 0.85, 0.78),
            "script": color(1.0, 0.86, 0.60),
            "accent": mix(color(1.0, 0.58, 0.22), color(1.1, 0.36, 0.09), heat),
            "shout": mix(color(1.0, 0.93, 0.82), color(1.15, 0.62, 0.30), heat),
            "ice": color(0.42, 0.80, 1.05),
            "wood": color(1.02, 0.70, 0.40),
        }

    def draw(self, t, heat):
        """Return the colour and the opacity of the words and of their reflection, or ``None`` when there are none.

        ``heat``, from 0 to 1, warms the colours of the words along with the scene.
        """
        layers, tones = None, self.tones(heat)
        for v in self.verses:
            if not v["start"] - 1.0 < t < v["gone"]:
                continue
            blows = [(p, EFFECTS[p["effect"]]) for p in v["words"] if p["effect"] and EFFECTS[p["effect"]].blow is not None]
            focus = 0.0 if v["focus"] is None else smoothstep(-0.05, 0.3, t - v["focus"]["start"])
            for p in v["words"]:
                s = max(0.0, (t - p["exit_start"]) / p["exit_duration"])
                if s >= 1:
                    continue
                q, effect = {**NEUTRAL, "color": tones[p["kind"]], "echoes": []}, EFFECTS.get(p["effect"])
                if effect:
                    effect(p, q, Moment(t, p, v))
                if effect and effect.entrance:
                    e = effect.entrance(p, q, Moment(t, p, v))
                else:
                    e = ENTRANCES[v["entrances"][p["half"]]](p, q, Moment(t, p, v, PACE[v["section"]]))
                if e <= 0:
                    continue
                q["alpha"] *= e
                if p["kind"] == "base":
                    q["light"] *= mix(1.0, 0.86, smoothstep(0.05, 0.6, t - p["end"]))
                if not v["intense"]:
                    q["dy"] += 1.8 * math.sin(t * 0.9 + p["cx"] * 0.0035)
                for source, striker in blows:
                    if source is not p:
                        impact(q, Moment(t, source, v).after - striker.blow, 6.0, p["seed"])
                if focus and p is not v["focus"]:
                    q["blur"] += 4.5 * focus
                    q["alpha"] *= 1 - 0.42 * focus
                if s > 0:
                    q["alpha"] *= EXITS[p["exit"]](p, q, s)
                if v["invisible"] and p["half"] == 0:
                    vanish = smoothstep(0.05, 0.75, t - v["half_end"])
                    q["mirror_alpha"] = 1.0 / max(1 - 0.94 * vanish, 0.06)
                    q["alpha"] *= 1 - 0.94 * vanish
                if q["alpha"] < 0.004:
                    continue
                drawings = []
                for ex, ey, ea, *more in q["echoes"]:
                    scale, blur, changes = (*more, *(1.0, 1.2, {})[len(more):])
                    ghost = {**q, "dx": q["dx"] + ex, "dy": q["dy"] + ey, "sx": q["sx"] * scale, "sy": q["sy"] * scale, "blur": q["blur"] + blur, **changes}
                    if "tone" in changes:
                        ghost["color"] = tones[changes["tone"]]
                    drawings.append((self.shapes.trace(p, ghost, t), q["alpha"] * ea, q["alpha"] * ea))
                drawings.append((self.shapes.trace(p, q, t), q["alpha"], min(1.0, q["alpha"] * q["mirror_alpha"])))
                for drawing, alpha, mirror_alpha in drawings:
                    if drawing:
                        if layers is None:
                            layers = torch.zeros(2, 4, self.shapes.rows, frame.width, device=DEVICE)
                        self.shapes.paint(layers, drawing, alpha, mirror_alpha)
        return layers
