"""The colours of the scene, taken from snow under the moon, under an overcast sky and inside a storm.

They hardly change with the song: what tells how intense it is, is the weather.
"""

import numpy as np

COLORS = {
    "tone": ((0.80, 0.92, 1.08), (0.78, 0.84, 0.92), (0.66, 0.74, 0.84), (0.58, 0.68, 0.80)),
    "zenith": ((0.0024, 0.0048, 0.0100), (0.0110, 0.0140, 0.0190), (0.0050, 0.0068, 0.0098), (0.0026, 0.0037, 0.0056)),
    "horizon": ((0.0150, 0.0260, 0.0440), (0.0520, 0.0620, 0.0780), (0.0230, 0.0290, 0.0385), (0.0120, 0.0158, 0.0220)),
    "fill": ((0.088, 0.116, 0.164), (0.172, 0.194, 0.226), (0.094, 0.110, 0.136), (0.056, 0.068, 0.087)),
    "ambient": ((0.0180, 0.0270, 0.0430), (0.0450, 0.0535, 0.0670), (0.0200, 0.0250, 0.0335), (0.0110, 0.0143, 0.0200)),
    "powder": ((0.060, 0.080, 0.114), (0.134, 0.150, 0.176), (0.052, 0.062, 0.078), (0.028, 0.035, 0.046)),
    "flake": ((0.78, 0.88, 1.02), (0.90, 0.94, 1.00), (0.76, 0.82, 0.90), (0.58, 0.65, 0.74)),
}


def stage(storm):
    """Point of the palette for a strength of the storm: 0 is soft, 0.4 normal, 0.78 intense and 1 very intense."""
    return float(np.interp(storm, (0.14, 0.52, 0.88, 1.1), (0.0, 0.40, 0.78, 1.0)))
