"""Everything that goes through FFmpeg: reading audio, encoding frames and joining clips."""

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from .errors import LyriclyError
from .geometry import frame

BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
AAC = ["-c:a", "aac", "-b:a", "320k"]
NVENC = ["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-b:v", "0", "-bf", "3", "-spatial-aq", "1", "-temporal-aq", "1"]
PRESETS = {
    "h264": ["h264_nvenc", "-cq", "21", "-profile:v", "high"],
    "h265": ["hevc_nvenc", "-cq", "21", "-tag:v", "hvc1"],
    "av1": ["av1_nvenc", "-cq", "26"],
}
DEFAULT_PRESET = "h264"


@lru_cache(maxsize=None)
def ffmpeg_path():
    """Find FFmpeg in ``LYRICLY_FFMPEG``, in the PATH or in ``.tools/ffmpeg`` of the current folder."""
    configured = os.environ.get("LYRICLY_FFMPEG")
    if configured:
        if not Path(configured).is_file():
            raise LyriclyError(f"LYRICLY_FFMPEG points to {configured}, which does not exist")
        return configured
    found = shutil.which("ffmpeg")
    if found:
        return found
    name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for path in sorted(Path(".tools/ffmpeg").glob(f"**/bin/{name}")):
        return str(path.resolve())
    raise LyriclyError("FFmpeg was not found; install it, or set LYRICLY_FFMPEG to its path")


def run(*arguments, **options):
    """Run FFmpeg quietly, overwriting the output."""
    result = subprocess.run([ffmpeg_path(), "-y", "-v", "error", *map(str, arguments)], stderr=subprocess.PIPE, **options)
    if result.returncode:
        raise LyriclyError(f"FFmpeg failed: {result.stderr.decode(errors='replace').strip()}")


@lru_cache(maxsize=None)
def has_encoder(name):
    """Check that FFmpeg, the driver and the graphics card can use an encoder."""
    probe = [ffmpeg_path(), "-v", "error", "-f", "lavfi", "-i", "color=size=320x240:rate=60:duration=0.1", "-c:v", name, "-f", "null", "-"]
    return subprocess.run(probe, stderr=subprocess.DEVNULL).returncode == 0


def video_codec(preset=DEFAULT_PRESET):
    """Return the settings of a preset for NVENC; ``h264`` falls back to x264 when the graphics card does not offer it."""
    encoder = PRESETS[preset][0]
    peak = round(40 * frame.density**2)
    rate = ["-maxrate", f"{peak}M", "-bufsize", f"{2 * peak}M", "-g", str(2 * frame.fps)]
    if has_encoder(encoder):
        return ["-c:v", *PRESETS[preset], *NVENC, *rate]
    if preset == "h264":
        return ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-profile:v", "high", *rate]
    raise LyriclyError(f"{encoder} is not available with this graphics card, driver or FFmpeg; use --preset h264")


def open_encoder(output, audio=None, start=0.0, duration=None, preset=DEFAULT_PRESET):
    """Start an encoder that takes raw RGB frames on its standard input."""
    sound = ["-ss", f"{start:.4f}", "-t", f"{duration:.4f}", "-i", str(audio)] if audio else []
    tracks = ["-map", "0:v", "-map", "1:a", *AAC] if audio else ["-map", "0:v"]
    return subprocess.Popen(
        [
            ffmpeg_path(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{frame.width}x{frame.height}", "-r", str(frame.fps), "-i", "-",
            *sound, *tracks, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", *video_codec(preset), *BT709, "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE,
    )


def save_png(pixels, width, height, output):
    """Write one raw RGB frame as a PNG."""
    run("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-i", "-", "-frames:v", "1", output, input=pixels)


def convert_audio(source, output, rate, channels):
    """Convert any audio file to a 16-bit WAV."""
    output.parent.mkdir(parents=True, exist_ok=True)
    run("-i", source, "-map", "0:a:0", "-ar", rate, "-ac", channels, "-c:a", "pcm_s16le", output)


def join_segments(segments, audio, title, output):
    """Concatenate silent segments and add the song, without encoding the picture again."""
    listing = segments[0].parent / "segments.txt"
    listing.write_text("".join(f"file '{path.name}'\n" for path in segments), encoding="utf-8")
    run(
        "-f", "concat", "-safe", "0", "-i", listing, "-i", audio, "-map", "0:v", "-map", "1:a:0", "-c:v", "copy", *AAC,
        "-metadata", f"title={title}", "-movflags", "+faststart", output,
    )


def crossfade(clips, output, fade=0.6, preset=DEFAULT_PRESET):
    """Join ``(path, duration)`` clips with a crossfade of picture and sound."""
    if len(clips) == 1:
        shutil.copyfile(clips[0][0], output)
        return
    graph, video, sound, total = [], "0:v", "0:a", clips[0][1]
    for k, (_, duration) in enumerate(clips[1:], 1):
        graph.append(f"[{video}][{k}:v]xfade=transition=fade:duration={fade}:offset={total - fade:.4f}[v{k}]")
        graph.append(f"[{sound}][{k}:a]acrossfade=d={fade}[a{k}]")
        video, sound, total = f"v{k}", f"a{k}", total + duration - fade
    inputs = [argument for path, _ in clips for argument in ("-i", path)]
    run(
        *inputs, "-filter_complex", ";".join(graph), "-map", f"[{video}]", "-map", f"[{sound}]", *video_codec(preset), "-pix_fmt", "yuv420p",
        *BT709, *AAC, "-movflags", "+faststart", output,
    )
