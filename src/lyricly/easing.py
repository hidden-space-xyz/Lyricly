"""Curves that make every change gradual."""


def mix(a, b, u):
    return a + (b - a) * u


def smoothstep(a, b, x):
    """Ease from 0 at ``a`` to 1 at ``b``."""
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


def ease_out(u):
    """Cubic easing that starts fast and ends slowly."""
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


def keyframes(points, t):
    """Interpolate a list of ``(time, value)`` points with smooth easing."""
    for (a, x), (b, y) in zip(points, points[1:]):
        if t <= b:
            return mix(x, y, smoothstep(a, b, t))
    return points[-1][1]
