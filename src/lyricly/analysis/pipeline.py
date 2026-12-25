"""Run the whole analysis of a song, skipping the stages that are already done."""

import json

from ..errors import LyriclyError
from ..project import write_json
from ..script import parse_lyrics
from .alignment import align, consolidate
from .music import analyze_music


def analyze(project, force=False):
    """Produce ``timing.json`` and ``output/work/features.npz`` from the audio and the lyrics."""
    if not project.audio.is_file():
        raise LyriclyError(f"the audio file {project.audio} does not exist")
    if force or not project.timing.exists():
        _time_lyrics(project, force)
    if force or not project.features.exists():
        print("measuring the music", flush=True)
        analyze_music(project)


def _time_lyrics(project, force):
    from .separation import separate
    from .transcription import force_align, load_model, load_vocals, transcribe

    lyrics = parse_lyrics(project.require(project.lyrics, "new").read_text(encoding="utf-8"))
    if force or not (project.stems / "vocals16k.wav").exists():
        print("separating the vocals", flush=True)
        separate(project)
    print("loading Whisper", flush=True)
    model, vocals = load_model(), load_vocals(project)
    if force or not project.transcript.exists():
        print("transcribing the vocals", flush=True)
        write_json(project.transcript, transcribe(model, vocals, project.language))
    transcript = json.loads(project.transcript.read_text(encoding="utf-8"))
    print("aligning the lyrics", flush=True)
    verses = align(lyrics, transcript["words"])
    language = project.language or transcript["language"]
    skipped = force_align(model, vocals, verses, language)
    if skipped:
        print(f"{skipped} verses could not be refined and keep the timing of the transcription")
    estimated = [word["text"] for verse in verses for word in verse["words"] if word.get("estimated")]
    if estimated:
        print(f"words not heard, check them in timing.json: {', '.join(estimated)}")
    write_json(project.timing, {"language": language, "verses": consolidate(verses, project.vocal_start, project.vocal_end)})
