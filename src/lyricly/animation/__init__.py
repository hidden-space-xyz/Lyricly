"""What the words do over time: how they enter, what their tags do to them and how they leave.

Each animation is a function that receives a word ``p`` and changes its state ``q``, whose neutral values are in
``render/word_shapes.py``. Registering it is enough for the script or the lyrics to accept its name.
"""

from .effects import EFFECTS
from .entrances import ENTRANCES
from .exits import EXITS

__all__ = ["EFFECTS", "ENTRANCES", "EXITS"]
