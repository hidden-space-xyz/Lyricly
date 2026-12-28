"""Render stills, previews and whole songs, splitting long jobs between processes."""

import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf
import torch
from PIL import Image

from .. import ffmpeg
from ..backgrounds import load_scene, load_thumbnail
from ..errors import LyriclyError
from ..geometry import frame
from ..script import load_verses

SEGMENT_SECONDS = 55
SEED = 7


def song_duration(project):
    if not project.audio.is_file():
        raise LyriclyError(f"the audio file {project.audio} does not exist")
    return sf.info(str(project.audio)).duration


def build_scene(project, load=load_scene):
    """Load a project and prepare everything needed to draw its frames with the class that ``load`` finds."""
    import numpy as np

    torch.manual_seed(SEED)
    verses = load_verses(project)
    with np.load(project.require(project.features, "analyze")) as features:
        notes = features["notes"].tolist()
    timeline = project.background.Timeline(verses, song_duration(project), notes, project.curves, project.events)
    return load(project.background)(project, verses, timeline)


def render_stills(project, times, folder):
    """Save the frames at the given seconds as PNG files."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    with torch.inference_mode():
        scene = build_scene(project)
        for t in times:
            scene.reset()
            path = folder / f"{t:07.2f}.png"
            ffmpeg.save_png(scene.frame(t).cpu().numpy().tobytes(), frame.width, frame.height, path)
            paths.append(path)
    return paths


def render_thumbnail(project, output, t=None):
    """Save the thumbnail of the song as a PNG file, at the given second or at the one that its background prefers."""
    output = output.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        scene = build_scene(project, load_thumbnail)
        if t is None:
            t = scene.moment() if project.thumbnail_time is None else project.thumbnail_time
        Image.fromarray(scene.frame(t).cpu().numpy()).save(output, optimize=True)
    return output


def render_clip(project, start, stop, output, sound, preset=ffmpeg.DEFAULT_PRESET):
    """Render ``[start, stop)`` seconds into one file, with or without the song."""
    fps = frame.fps
    first, last = round(start * fps), round(stop * fps)
    deep = preset in ffmpeg.DEEP
    with torch.inference_mode():
        scene = build_scene(project)
        encoder = ffmpeg.open_encoder(output, project.audio if sound else None, first / fps, (last - first) / fps, preset)
        began = time.time()
        for n in range(first, last):
            encoder.stdin.write(scene.frame(n / fps, deep).cpu().numpy().data)
            if (n - first) % 600 == 599:
                print(f"{output.stem}: {n / fps:.1f}s, {(n - first + 1) / (time.time() - began):.1f} fps", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise LyriclyError(f"FFmpeg failed while encoding {output}")


def _render_parallel(project, ranges, jobs, sound, name, preset):
    project.segments.mkdir(parents=True, exist_ok=True)
    paths = [project.segments / f"{name}_{k:02d}.mp4" for k in range(len(ranges))]

    def launch(task):
        (start, stop), path = task
        command = [sys.executable, "-X", "utf8", "-m", "lyricly", "clip", str(project.folder), f"{start}-{stop}", "--output", str(path)]
        command += ["--preset", preset, "--resolution", frame.resolution, "--fps", str(frame.fps)]
        return subprocess.run(command if sound else [*command, "--mute"]).returncode

    with ThreadPoolExecutor(max(1, jobs)) as pool:
        codes = list(pool.map(launch, zip(ranges, paths)))
    if any(codes):
        raise LyriclyError("some segments could not be rendered")
    return paths


def render_preview(project, ranges, output, jobs=2, preset=ffmpeg.DEFAULT_PRESET):
    """Render a few fragments and join them with crossfades."""
    paths = _render_parallel(project, ranges, jobs, True, "preview", preset)
    ffmpeg.crossfade([(path, stop - start) for path, (start, stop) in zip(paths, ranges)], output, preset=preset)
    return output


def render_song(project, output, jobs=2, preset=ffmpeg.DEFAULT_PRESET):
    """Render the whole song in segments and join them without encoding again."""
    duration = song_duration(project)
    count = max(1, math.ceil(duration / SEGMENT_SECONDS))
    cuts = [round(duration * k / count * frame.fps) / frame.fps for k in range(count + 1)]
    paths = _render_parallel(project, list(zip(cuts, cuts[1:])), jobs, False, "segment", preset)
    ffmpeg.join_segments(paths, project.audio, project.title, output)
    return output
