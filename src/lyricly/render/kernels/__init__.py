"""CUDA kernels that draw the picture, compiled when a scene is created.

Each ``.cu`` file is compiled after ``common.cu``, with the geometry of the frame and the constants that Python
gives it as macros. The kernels that only one background uses are in its own folder, and they can include, besides its
own files, the ones that every background shares: ``view.cu``, with what a camera held by hand sees at each pixel,
``lettering.cu``, which reads the layer of the words, and ``relief.cu``, with the noise that shapes the ground.
"""

import os
from importlib.resources import files

import torch

from ...geometry import CX, FOCAL, frame, H, W

SOURCES = files(__package__)
BLOCK = 16
os.environ.setdefault("CUDA_HOME", str(SOURCES))


def _literal(value):
    return f"{value!r}f" if isinstance(value, float) else str(value)


class Kernel:
    """A compiled function that runs once per pixel or once per point; its tensors must be contiguous."""

    def __init__(self, launch):
        self.launch = launch

    def __call__(self, rows, columns, *arguments):
        """Run for every pixel of an image."""
        self.launch(grid=(-(-columns // BLOCK), -(-rows // BLOCK), 1), block=(BLOCK, BLOCK, 1), args=list(arguments))

    def scatter(self, count, *arguments):
        """Run for every point of a list."""
        self.launch(grid=(-(-count // BLOCK**2), 1, 1), block=(BLOCK**2, 1, 1), args=list(arguments))

    def spread(self, count, *arguments):
        """Run for a few points that take long and do not go through the same steps, each one on its own."""
        self.launch(grid=(count, 1, 1), block=(1, 1, 1), args=list(arguments))


def _find(name, folder):
    own = folder / f"{name}.cu"
    return own if own.is_file() else SOURCES / f"{name}.cu"


def load(file, *names, folder=SOURCES, include=(), tables=None, fast=False, **constants):
    """Compile a ``.cu`` file of a folder, after the ones of ``include``, and return the kernels with the given names.

    ``fast`` rounds the last digits less carefully, which takes half the time. It suits what is drawn anew in every
    frame, and not what a simulation or a shape is built on, where a tiny difference grows.
    """
    from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

    constants = dict(W=W, H=H, CX=CX, FOCAL=FOCAL, DENSITY=float(frame.density)) | constants
    code = [f"#define {key} {_literal(value)}\n" for key, value in constants.items()]
    for key, values in (tables or {}).items():
        code.append(f"static const __device__ float {key}[] = {{{', '.join(_literal(float(v)) for v in values)}}};\n")
    code += [source.read_text(encoding="utf-8") for source in (SOURCES / "common.cu", *(_find(name, folder) for name in (*include, file)))]
    binary, _ = _nvrtc_compile("".join(code), names[0], nvcc_options=["-use_fast_math" if fast else "-fmad=false"])
    module = _cuda_load_module(binary, list(names))
    return [Kernel(module[name]) for name in names]
