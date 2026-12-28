"""A song project: a folder with an ``input`` folder for the sources and an ``output`` folder for the results."""

import json
import shutil
import tomllib
from pathlib import Path

from .backgrounds import BACKGROUNDS, DEFAULT_BACKGROUND, load_background
from .errors import LyriclyError

SETTINGS = {
    "title": str,
    "artist": str,
    "audio": str,
    "language": str,
    "background": str,
    "linger": (int, float),
    "calm": bool,
    "thumbnail_time": (int, float),
    "vocals": dict,
    "curves": dict,
    "events": dict,
}


class Project:
    """Paths and settings of one song folder, read from its ``input/song.toml``."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.input = self.folder / "input"
        self.results = self.folder / "output"
        config = self.input / "song.toml"
        if not config.is_file():
            raise LyriclyError(f"{config} does not exist; create the project with 'lyricly new'")
        try:
            data = tomllib.loads(config.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            raise LyriclyError(f"{config}: {error}") from error
        self._validate(config, data)
        self.audio = (self.input / data["audio"]).resolve()
        self.title = data.get("title") or self.folder.name
        self.artist = data.get("artist") or None
        self.language = data.get("language") or None
        self.background = load_background(data.get("background", DEFAULT_BACKGROUND))
        self.linger = data.get("linger", 0.0)
        self.calm = data.get("calm", False)
        self.thumbnail_time = data.get("thumbnail_time")
        self.vocal_start = data.get("vocals", {}).get("start")
        self.vocal_end = data.get("vocals", {}).get("end")
        self.curves = data.get("curves", {})
        self.events = data.get("events", {})
        self.lyrics = self.input / "lyrics.txt"
        self.script = self.input / "script.txt"
        self.timing = self.input / "timing.json"
        self.work = self.results / "work"
        self.stems = self.work / "stems"
        self.transcript = self.work / "transcript.json"
        self.features = self.work / "features.npz"
        self.words = self.work / "words"
        self.segments = self.work / "segments"
        self.output = self.results / f"{self.folder.name}.mp4"
        self.preview = self.results / f"{self.folder.name}-preview.mp4"
        self.thumbnail = self.results / f"{self.folder.name}-thumbnail.png"

    @staticmethod
    def _validate(config, data):
        for key, value in data.items():
            if key not in SETTINGS:
                raise LyriclyError(f"{config}: unknown setting '{key}'")
            if not isinstance(value, SETTINGS[key]):
                raise LyriclyError(f"{config}: '{key}' has the wrong type")
        if "audio" not in data:
            raise LyriclyError(f"{config}: 'audio' is required")
        background = data.get("background", DEFAULT_BACKGROUND)
        if background not in BACKGROUNDS:
            raise LyriclyError(f"{config}: unknown background '{background}'; use one of {', '.join(BACKGROUNDS)}")
        timeline = load_background(background).Timeline
        for key, value in data.get("vocals", {}).items():
            if key not in ("start", "end") or not isinstance(value, (int, float)):
                raise LyriclyError(f"{config}: [vocals] only accepts numeric 'start' and 'end'")
        for name, points in data.get("curves", {}).items():
            if name not in timeline.curve_names():
                raise LyriclyError(f"{config}: unknown curve '{name}'; use one of {', '.join(timeline.curve_names())}")
            if not _is_table(points, 2) or not points:
                raise LyriclyError(f"{config}: curve '{name}' must be a list of [seconds, value] pairs")
            if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
                raise LyriclyError(f"{config}: the times of curve '{name}' must increase")
        for name, rows in data.get("events", {}).items():
            if name not in timeline.EVENTS:
                raise LyriclyError(f"{config}: unknown event '{name}'; use one of {', '.join(timeline.EVENTS)}")
            size = timeline.EVENTS[name]
            if not (_is_numbers(rows) if size == 1 else _is_table(rows, size)):
                shape = "numbers" if size == 1 else f"rows of {size} numbers"
                raise LyriclyError(f"{config}: event '{name}' must be a list of {shape}")

    def require(self, path, command):
        """Return ``path``, or explain which command produces it."""
        if not path.exists():
            raise LyriclyError(f"{path} is missing; run 'lyricly {command} {self.folder}' first")
        return path

    def read_timing(self):
        return json.loads(self.require(self.timing, "analyze").read_text(encoding="utf-8"))


def _is_numbers(values):
    return isinstance(values, list) and all(isinstance(v, (int, float)) for v in values)


def _is_table(rows, size):
    return isinstance(rows, list) and all(_is_numbers(row) and len(row) == size for row in rows)


def create_project(folder, audio, lyrics, title=None, artist=None, language=None):
    """Create a song folder with copies of the audio and the lyrics."""
    folder, audio, lyrics = Path(folder).resolve(), Path(audio), Path(lyrics)
    inputs = folder / "input"
    if (inputs / "song.toml").exists():
        raise LyriclyError(f"{folder} already contains a project")
    for path in (audio, lyrics):
        if not path.is_file():
            raise LyriclyError(f"{path} does not exist")
    for path in (inputs, folder / "output"):
        path.mkdir(parents=True, exist_ok=True)
    target = inputs / f"song{audio.suffix.lower()}"
    for source, copy in ((audio, target), (lyrics, inputs / "lyrics.txt")):
        if source.resolve() != copy.resolve():
            shutil.copyfile(source, copy)
    settings = [f"title = {json.dumps(title or folder.name, ensure_ascii=False)}", f'audio = "{target.name}"', "calm = true"]
    if artist:
        settings.insert(1, f"artist = {json.dumps(artist, ensure_ascii=False)}")
    if language:
        settings.append(f"language = {json.dumps(language)}")
    (inputs / "song.toml").write_text("\n".join(settings) + "\n", encoding="utf-8")
    return Project(folder)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
