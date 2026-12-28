"""Command line interface."""

import argparse
import hashlib
import json
import sys
from importlib.resources import files
from pathlib import Path

from . import __version__
from .errors import LyriclyError
from .ffmpeg import DEFAULT_PRESET, PRESETS
from .geometry import frame, FRAME_RATES, RESOLUTIONS
from .project import Project, create_project


def seconds_range(text):
    """Parse ``start-end`` in seconds."""
    try:
        start, stop = (float(part) for part in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a range like 22-39.5") from None
    if stop <= start:
        raise argparse.ArgumentTypeError(f"the range '{text}' ends before it starts")
    return start, stop


def analyze(project, force=False):
    from .analysis.pipeline import analyze as run

    run(project, force)
    print(f"timing in {project.timing}")


def write_script(project, force=False):
    import numpy as np

    from . import autoscript

    if project.script.exists() and not force:
        raise LyriclyError(f"{project.script} already exists; use --force to replace it")
    lyrics = project.require(project.lyrics, "new").read_text(encoding="utf-8")
    with np.load(project.require(project.features, "analyze")) as features:
        text = autoscript.write_script(lyrics, project.read_timing(), features["energy"], features["kick"][:, 0], getattr(project.background, "SWAPS", None))
    project.script.write_text(text, encoding="utf-8")
    print(f"script in {project.script}")


def words_signature(verses, area):
    """Summarize everything that decides the shape and the place of the words."""
    package = files("lyricly")
    sources = [package / "geometry.py", *(package / "text").iterdir(), *(package / "assets" / "fonts").iterdir()]
    content = [[v["section"], v["fonts"], [[p["text"], p["kind"], p["half"], p["line"]] for p in v["words"]]] for v in verses]
    digest = hashlib.sha256(json.dumps([repr(area), content]).encode())
    for source in sorted((source for source in sources if source.is_file()), key=lambda source: source.name):
        digest.update(source.read_bytes())
    return digest.hexdigest()


def draw_words(project):
    """Draw the words and lay them out, unless the last ones are still valid."""
    from .script import load_verses
    from .text.layout import lay_out
    from .text.masks import draw_masks

    verses = load_verses(project)
    signature, record = words_signature(verses, project.background.AREA), project.words / "signature.txt"
    if record.exists() and record.read_text(encoding="utf-8") == signature:
        return
    record.unlink(missing_ok=True)
    layout = lay_out(project, verses, draw_masks(project, verses))
    record.write_text(signature, encoding="utf-8")
    print(f"{sum(map(len, layout))} words drawn")


def default_ranges(project):
    """Pick the start of each section, up to four, for a preview."""
    from .script import load_verses
    from .timeline import group_sections

    spans = group_sections(load_verses(project))
    chosen = spans if len(spans) <= 4 else [spans[round(k * (len(spans) - 1) / 3)] for k in range(4)]
    return [(round(max(0.0, start - 1.0), 2), round(min(end, start + 11.0), 2)) for _, start, end in chosen]


def run_command(options):
    if options.command == "new":
        project = create_project(options.project, options.audio, options.lyrics, options.title, options.artist, options.language)
        print(f"project created in {project.folder}")
        return
    project = Project(options.project)
    if "resolution" in options:
        frame.configure(options.resolution, getattr(options, "fps", frame.fps))
    if options.command == "analyze":
        analyze(project, options.force)
    elif options.command == "script":
        write_script(project, options.force)
    elif options.command == "words":
        draw_words(project)
    elif options.command == "make":
        analyze(project)
        if not project.script.exists():
            write_script(project)
        _render(project, options.output or project.output, options.jobs, options.preset)
    elif options.command == "render":
        _render(project, options.output or project.output, options.jobs, options.preset)
    elif options.command == "preview":
        from .render.driver import render_preview

        draw_words(project)
        print(f"preview in {render_preview(project, options.ranges or default_ranges(project), options.output or project.preview, options.jobs, options.preset)}")
    elif options.command == "stills":
        from .render.driver import render_stills

        draw_words(project)
        for path in render_stills(project, options.times, options.output or project.work / "stills"):
            print(path)
    elif options.command == "thumbnail":
        from .render.driver import render_thumbnail

        draw_words(project)
        for path in render_thumbnail(project, options.output or project.thumbnail, options.time):
            print(path)
    elif options.command == "clip":
        from .render.driver import render_clip

        render_clip(project, *options.range, options.output, not options.mute, options.preset)


def _render(project, output, jobs, preset):
    from .render.driver import render_song

    draw_words(project)
    print(f"video in {render_song(project, output, jobs, preset)}")


def build_parser():
    parser = argparse.ArgumentParser(prog="lyricly", description="Turn a song and its lyrics into a cinematic lyric video.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, summary):
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("project", type=Path, help="folder of the song project")
        return command

    new = add("new", "create a project from an audio file and a text file with the lyrics")
    new.add_argument("--audio", type=Path, required=True)
    new.add_argument("--lyrics", type=Path, required=True)
    new.add_argument("--title", help="title of the song; the name of the folder when omitted")
    new.add_argument("--artist", help="name that signs the thumbnail")
    new.add_argument("--language", help="language code of the lyrics, such as en or es; detected when omitted")
    add("analyze", "time every word and measure the music").add_argument("--force", action="store_true", help="repeat the stages already done")
    add("script", "write a first script automatically").add_argument("--force", action="store_true", help="replace the existing script")
    add("words", "draw the words and fit them in the frame")
    stills = add("stills", "render single frames")
    stills.add_argument("times", type=float, nargs="+", help="seconds of the song")
    stills.add_argument("--output", type=Path, help="folder for the images")
    thumbnail = add("thumbnail", "draw the thumbnail of the video, with the title and the name of the artist")
    thumbnail.add_argument("--time", type=float, help="second of the song; thumbnail_time of song.toml, or the one that suits the background, by default")
    thumbnail.add_argument("--output", type=Path, help="path of the image, which is saved as PNG and as JPEG")
    thumbnail.add_argument("--resolution", type=str.lower, choices=RESOLUTIONS, default="4k", help="size of the image (default: 4k)")
    preview = add("preview", "render a short sample of the video")
    preview.add_argument("ranges", type=seconds_range, nargs="*", help="fragments like 22-39.5; the start of up to four sections by default")
    render = add("render", "render the whole video")
    make = add("make", "run every stage that is missing and render the whole video")
    for command in (preview, render, make):
        command.add_argument("--output", type=Path, help="path of the video")
        command.add_argument("--jobs", type=int, default=2, help="processes rendering at the same time (default: 2)")
    clip = add("clip", "render one fragment in this process; used by the other commands")
    clip.add_argument("range", type=seconds_range)
    clip.add_argument("--output", type=Path, required=True)
    clip.add_argument("--mute", action="store_true")
    for command in (preview, render, make, clip):
        command.add_argument("--preset", choices=PRESETS, default=DEFAULT_PRESET, help=f"video codec (default: {DEFAULT_PRESET})")
        command.add_argument("--fps", type=int, choices=FRAME_RATES, default=frame.fps, help=f"frames per second (default: {frame.fps})")
    for command in (stills, preview, render, make, clip):
        command.add_argument("--resolution", type=str.lower, choices=RESOLUTIONS, default=frame.resolution, help=f"size of the picture (default: {frame.resolution})")
    return parser


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        run_command(build_parser().parse_args())
    except LyriclyError as error:
        sys.exit(f"error: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
