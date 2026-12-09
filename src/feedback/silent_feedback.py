from cl import Neurons

from ..feedback import BaseFeedback

class SilentFeedback(BaseFeedback):
    """
    Placeholder feedback class that does not perform an stimulation
    """
    def __init__(
        self,
        neurons:      Neurons,
        duration_sec: float
        ):
        super().__init__(neurons)
        self._last_stim_duration_us = 0
        self._duration_us           = int(duration_sec * 1_000_000)
        self.name                   = f"silent-{duration_sec}_sec"

    def run(self, **kwargs):
        """ Do not do anything. """
        ...

    def stop(self):
        """ Do not do anything. """
        ...