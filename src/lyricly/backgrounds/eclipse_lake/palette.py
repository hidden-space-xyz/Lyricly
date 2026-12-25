"""The colours of the scene, which tell how intense the song is: blue, white, orange and red."""

import numpy as np

from ...easing import mix, smoothstep

COLORS = {
    "tone": ((0.46, 0.80, 1.30), (0.86, 0.86, 0.86), (1.26, 0.45, 0.09), (1.55, 0.11, 0.055)),
    "zenith": ((0.0016, 0.0044, 0.0115), (0.0046, 0.0048, 0.0056), (0.0062, 0.0029, 0.0018), (0.0058, 0.0009, 0.0010)),
    "horizon": ((0.0085, 0.0240, 0.0430), (0.0265, 0.0265, 0.0275), (0.0700, 0.0225, 0.0048), (0.0780, 0.0060, 0.0034)),
    "shade": ((0.0060, 0.0145, 0.0260), (0.0130, 0.0130, 0.0136), (0.0220, 0.0084, 0.0036), (0.0195, 0.0024, 0.0022)),
    "bright": ((0.45, 0.80, 1.30), (0.92, 0.92, 0.92), (1.50, 0.205, 0.040), (1.90, 0.095, 0.045)),
    "deep": ((0.16, 0.46, 1.25), (0.80, 0.80, 0.80), (1.30, 0.25, 0.022), (1.60, 0.026, 0.016)),
    "flame": ((0.40, 0.75, 1.45), (1.00, 1.00, 1.00), (2.20, 0.66, 0.11), (2.40, 0.16, 0.07)),
}


def palette(heat):
    """Blend the soft, normal, intense and very intense colours; one row for each entry of ``COLORS``."""
    soft, normal, intense, extreme = np.moveaxis(np.array(list(COLORS.values()), dtype=np.float32), 1, 0)
    warm = mix(mix(soft, normal, smoothstep(0.0, 0.40, heat)), intense, smoothstep(0.40, 0.78, heat))
    return mix(warm, extreme, smoothstep(0.89, 1.0, heat))
