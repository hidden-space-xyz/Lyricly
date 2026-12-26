"""The colours of the scene, taken from pale sand under the moon and from the ochre air of a sandstorm at night.

They hardly change with the song: what tells how intense it is, is how much sand there is in the air.
"""

import numpy as np

COLORS = {
    "tone": ((0.90, 0.93, 1.00), (0.92, 0.90, 0.88), (0.92, 0.80, 0.66), (0.86, 0.70, 0.54)),
    "zenith": ((0.0022, 0.0042, 0.0090), (0.0050, 0.0066, 0.0100), (0.0050, 0.0050, 0.0056), (0.0040, 0.0035, 0.0033)),
    "horizon": ((0.0150, 0.0225, 0.0350), (0.0330, 0.0345, 0.0390), (0.0360, 0.0290, 0.0230), (0.0270, 0.0205, 0.0152)),
    "fill": ((0.070, 0.090, 0.128), (0.080, 0.090, 0.108), (0.078, 0.076, 0.074), (0.062, 0.056, 0.050)),
    "ambient": ((0.0170, 0.0240, 0.0370), (0.0240, 0.0280, 0.0350), (0.0230, 0.0225, 0.0230), (0.0170, 0.0155, 0.0145)),
    "powder": ((0.0560, 0.0490, 0.0430), (0.0660, 0.0560, 0.0465), (0.0600, 0.0455, 0.0330), (0.0450, 0.0320, 0.0215)),
    "grain": ((0.80, 0.74, 0.66), (0.80, 0.70, 0.57), (0.78, 0.62, 0.45), (0.70, 0.52, 0.35)),
}


def stage(storm):
    """Point of the palette for a strength of the storm: 0 is soft, 0.4 normal, 0.78 intense and 1 very intense."""
    return float(np.interp(storm, (0.10, 0.46, 0.88, 1.1), (0.0, 0.40, 0.78, 1.0)))
