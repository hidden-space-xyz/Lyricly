"""The backgrounds that a song can have, one per folder.

The package of a background offers ``Timeline``, with the curves and the events that it takes from the song, and
``AREA``, where the words fit. It can also have ``SWAPS``, with the transitions that the automatic script uses instead
of others because they suit the place better. Its module ``scene`` has ``Scene``, which draws it, and its module
``thumbnail`` has ``Thumbnail``, the same scene composed for the thumbnail of the song.
"""

from importlib import import_module
from pkgutil import iter_modules

BACKGROUNDS = tuple(sorted(module.name for module in iter_modules(__path__) if module.ispkg))
DEFAULT_BACKGROUND = "eclipse_lake"


def load_background(name):
    """Import the package of a background, which does not need PyTorch."""
    return import_module(f"{__name__}.{name}")


def load_scene(background):
    """Import the class that draws a background."""
    return import_module(f"{background.__name__}.scene").Scene


def load_thumbnail(background):
    """Import the class that draws the thumbnails of a background."""
    return import_module(f"{background.__name__}.thumbnail").Thumbnail
