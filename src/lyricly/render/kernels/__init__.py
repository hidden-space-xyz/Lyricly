"""CUDA kernels that draw the heaviest parts of the picture, compiled when a scene is created.

Each ``.cu`` file is compiled after ``common.cu``, with the constants that Python gives it as macros.
"""

import os
from importlib.resources import files

import torch

SOURCES = files(__package__)
BLOCK = 16
os.environ.setdefault("CUDA_HOME", str(SOURCES))


def _literal(value):
    if isinstance(value, float):
        return f"{value!r}f"
    return str(value)


class Kernel:
    """A function of a ``.cu`` file that runs once per pixel."""

    def __init__(self, file, name, tables=None, **constants):
        code = [f"#define {key} {_literal(value)}\n" for key, value in constants.items()]
        for key, values in (tables or {}).items():
            code.append(f"static const __device__ float {key}[] = {{{', '.join(_literal(float(v)) for v in values)}}};\n")
        code += [(SOURCES / source).read_text(encoding="utf-8") for source in ("common.cu", f"{file}.cu")]
        self.launch = torch.cuda._compile_kernel("".join(code), name, nvcc_options=["-fmad=false"])

    def __call__(self, rows, columns, *arguments):
        """Run the kernel for an image of the given size; its tensors must be contiguous."""
        grid = -(-columns // BLOCK), -(-rows // BLOCK), 1
        self.launch(grid=grid, block=(BLOCK, BLOCK, 1), args=list(arguments))
