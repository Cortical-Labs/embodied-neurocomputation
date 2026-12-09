from cl import Neurons

from ..encoding import BaseEncoding

class SilentEncoding(BaseEncoding):
    """
    Placeholder encoding class that does not perform any stimulation
    """
    def __init__(self, neurons: Neurons):
        super().__init__(neurons)
        self._last_stim_duration_us = 0
        self._duration_us           = 0
        self.name                   = "silent"

    def run(self, **kwargs):
        """ Do not do anything. """
        ...

    def stop(self):
        """ Do not do anything. """
        ...
