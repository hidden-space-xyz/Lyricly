"""The colours of the scene, taken from pale sand under the moon and from the ochre air of a sandstorm at night.

They hardly change with the song: what tells how intense it is, is how much sand there is in the air.
"""

import numpy as np

COLORS = {
    "tone": ((0.375, 0.455, 0.580), (0.400, 0.445, 0.515), (0.520, 0.435, 0.340), (0.500, 0.390, 0.280)),
    "zenith": ((0.0005, 0.0013, 0.0034), (0.0009, 0.0016, 0.0033), (0.0015, 0.0015, 0.0017), (0.0013, 0.0011, 0.0010)),
    "horizon": ((0.0036, 0.0070, 0.0130), (0.0072, 0.0094, 0.0136), (0.0130, 0.0102, 0.0080), (0.0102, 0.0075, 0.0054)),
    "fill": ((0.018, 0.029, 0.048), (0.023, 0.031, 0.044), (0.029, 0.028, 0.027), (0.024, 0.021, 0.018)),
    "ambient": ((0.0043, 0.0074, 0.0135), (0.0064, 0.0088, 0.0135), (0.0086, 0.0083, 0.0084), (0.0068, 0.0060, 0.0054)),
    "powder": ((0.0180, 0.0188, 0.0200), (0.0215, 0.0208, 0.0200), (0.0262, 0.0195, 0.0138), (0.0215, 0.0150, 0.0100)),
    "grain": ((0.40, 0.41, 0.43), (0.42, 0.40, 0.37), (0.47, 0.37, 0.27), (0.45, 0.33, 0.22)),
}


def stage(storm):
    """Point of the palette for a strength of the storm: 0 is soft, 0.4 normal, 0.78 intense and 1 very intense."""
    return float(np.interp(storm, (0.10, 0.46, 0.88, 1.1), (0.0, 0.40, 0.78, 1.0)))
