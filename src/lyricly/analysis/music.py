"""Measure what the scene reacts to: energy, bass, voice, drum hits and notes."""

import numpy as np
import soundfile as sf
import torch

from .. import ffmpeg
from .separation import RATE

FPS = 60
HOP = RATE // 100


def smooth(values, attack, release):
    result = np.zeros_like(values)
    for k in range(1, len(values)):
        speed = attack if values[k] > result[k - 1] else release
        result[k] = result[k - 1] + (values[k] - result[k - 1]) * speed
    return result


def spectrum(samples):
    window = torch.hann_window(2048)
    return torch.stft(torch.from_numpy(samples), 2048, HOP, window=window, return_complex=True).abs().numpy()


def find_hits(level, threshold, separation):
    """Return ``(seconds, strength)`` rows for the sudden rises of a signal sampled at 100 Hz."""
    flux = np.maximum(np.diff(level, prepend=0), 0)
    average = np.convolve(flux, np.ones(60) / 60, "same")
    hits = []
    for k in range(3, len(flux) - 3):
        if flux[k] == flux[k - 3 : k + 4].max() and flux[k] > average[k] * 1.6 + threshold:
            if not hits or k - hits[-1][0] > separation:
                hits.append((k, flux[k]))
    return np.array([(k / 100, strength) for k, strength in hits], dtype=np.float32).reshape(-1, 2)


def read_mono(path):
    return np.ascontiguousarray(sf.read(str(path), dtype="float32", always_2d=True)[0].mean(1))


def analyze_music(project):
    """Write ``features.npz``. Without stems the drums are taken from the mix and the voice is ignored."""
    mix_path = project.stems / "mix.wav"
    if not mix_path.exists():
        ffmpeg.convert_audio(project.audio, mix_path, RATE, 2)
    samples = read_mono(mix_path)
    mix = spectrum(samples)
    drums_path, vocals_path = project.stems / "drums.wav", project.stems / "vocals.wav"
    drums = spectrum(read_mono(drums_path)) if drums_path.exists() else mix
    vocals = spectrum(read_mono(vocals_path)) if vocals_path.exists() else np.zeros_like(mix)
    frames = np.arange(int(len(samples) / RATE * FPS) + 1) / FPS
    hops = np.arange(mix.shape[1]) / 100

    def follow(power, attack, release):
        level = np.sqrt(power / max(np.percentile(power, 97), 1e-6))
        return np.interp(frames, hops, smooth(np.clip(level, 0, 1.3), attack, release)).astype(np.float32)

    np.savez(
        project.features,
        energy=follow((mix**2).mean(0), 0.2, 0.03),
        bass=follow((mix[1:8] ** 2).mean(0), 0.6, 0.12),
        vocals=follow((vocals**2).mean(0), 0.5, 0.1),
        kick=find_hits(np.log1p(drums[2:7].mean(0)), 0.12, 14),
        snare=find_hits(np.log1p(drums[90:].mean(0) * 8), 0.10, 14),
        notes=find_hits(np.log1p(mix[8:120].mean(0)), 0.05, 130)[:, 0],
    )
