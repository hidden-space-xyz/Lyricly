"""Collections of animations that are found by name."""


class Registry(dict):
    """Functions by name, with traits that take the values of the registry when a function does not set them."""

    def __init__(self, **traits):
        super().__init__()
        self.traits = traits

    def add(self, **traits):
        """Register a function under its own name; a final underscore avoids the names that Python already uses."""

        def register(function):
            vars(function).update(self.traits | traits)
            self[function.__name__.rstrip("_")] = function
            return function

        return register
