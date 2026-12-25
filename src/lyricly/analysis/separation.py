"""Split the song into stems with Demucs."""

import soundfile as sf
import torch

from .. import ffmpeg
from ..errors import LyriclyError

RATE = 44100


def separate(project):
    """Write the full mix, the vocals and the drums as WAV files in the stems folder."""
    try:
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as error:
        raise LyriclyError("Demucs is not installed; run: pip install \"lyricly[analysis]\"") from error
    mix_path = project.stems / "mix.wav"
    ffmpeg.convert_audio(project.audio, mix_path, RATE, 2)
    samples, _ = sf.read(str(mix_path), dtype="float32", always_2d=True)
    model = get_model("htdemucs_ft")
    wave = torch.from_numpy(samples.T).contiguous()
    mean, deviation = wave.mean(), wave.std().clamp(min=1e-8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        sources = apply_model(model, ((wave - mean) / deviation)[None], device=device, split=True, overlap=0.25, shifts=1)[0]
    sources = sources * deviation + mean
    for name in ("vocals", "drums"):
        track = sources[model.sources.index(name)]
        sf.write(str(project.stems / f"{name}.wav"), track.cpu().numpy().T, RATE, subtype="PCM_16")
    ffmpeg.convert_audio(project.stems / "vocals.wav", project.stems / "vocals16k.wav", 16000, 1)
