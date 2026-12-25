"""Listen to the vocals with Whisper: a free transcription and a forced alignment of the lyrics."""

import os
import re
import sys
from pathlib import Path

import soundfile as sf
import torch

from ..errors import LyriclyError

RATE = 16000


def load_model():
    """Load Whisper from ``LYRICLY_WHISPER``, ``.tools/whisper-large-v3`` or the Hugging Face hub."""
    if sys.platform == "win32":
        os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise LyriclyError("faster-whisper is not installed; run: pip install \"lyricly[analysis]\"") from error
    local = Path(".tools/whisper-large-v3")
    name = os.environ.get("LYRICLY_WHISPER") or (str(local) if local.is_dir() else "large-v3")
    cuda = torch.cuda.is_available()
    return WhisperModel(name, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8")


def load_vocals(project):
    return sf.read(str(project.stems / "vocals16k.wav"), dtype="float32")[0]


def transcribe(model, audio, language=None):
    """Return the language and the words that Whisper hears, with their times."""
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        hallucination_silence_threshold=2.0,
    )
    words = [
        {"text": word.word.strip(), "start": round(word.start, 3), "end": round(word.end, 3)}
        for segment in segments
        for word in segment.words or []
    ]
    return {"language": info.language, "words": words}


def force_align(model, audio, verses, language):
    """Time every word again by aligning the real lyrics, one verse at a time with its neighbours.

    Adds ``forced_start``, ``forced_end`` and ``probability`` to the words. The verses in which the
    aligner splits the words differently keep only their first timing.
    """
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    tokenizer = Tokenizer(model.hf_tokenizer, True, task="transcribe", language=language)
    skipped = 0
    for k, verse in enumerate(verses):
        words = [word for near in verses[max(0, k - 1) : k + 2] for word in near["words"]]
        own = {id(word) for word in verse["words"]}
        start = max(0.0, words[0]["start"] - 0.15)
        stop = min(words[-1]["end"] + 0.3, start + 29.5)
        features = model.feature_extractor(audio[int(start * RATE) : int(stop * RATE)])
        encoded = model.encode(pad_or_trim(features))
        tokens = [token for word in words for token in tokenizer.encode(" " + _letters(word["text"]))]
        found = model.find_alignment(tokenizer, [tokens], encoded, features.shape[-1])[0]
        found = [item for item in found if _letters(item["word"])]
        if len(found) != len(words):
            skipped += 1
            continue
        for word, item in zip(words, found):
            if id(word) in own:
                word["forced_start"] = round(start + float(item["start"]), 3)
                word["forced_end"] = round(start + float(item["end"]), 3)
                word["probability"] = round(float(item["probability"]), 3)
    return skipped


def _letters(text):
    return re.sub(r"[^\w]", "", text)
