from abc import ABC, abstractmethod

from cl import Neurons

class BaseEncoding(ABC):
    """
    Wraps a stim plan to allow us to conveniently manipulate it.
    Ensure to declare self._duration_us and self._last_stim_duration_us!
    """
    _duration_us:           int
    """ Duration of the stim plan up to the START of the last stim in microseconds (us). """
    _last_stim_duration_us: int
    """ Duration of the LAST STIM in the stim plan in microseconds (us). """
    name:                   str = "encoding"
    """ Name of this encoding, can be accessed with str(...) """

    def __init__(self, neurons: Neurons):
        self.neurons           = neurons
        self.frames_per_second = neurons.get_frames_per_second()
        self.frame_duration_us = neurons.get_frame_duration_us()
        self._stim_plan        = neurons.create_stim_plan()

    def __str__(self) -> str:
        return self.name

    @property
    def duration_frames(self) -> int:
        """ Duration of the stim plan up to the START of the last stim in frames. """
        return int(self.duration_us / self.frame_duration_us)

    @property
    def duration_us(self) -> int:
        """ Duration of the stim plan up to the START of the last stim in microseconds (us). """
        return self._duration_us

    @property
    def last_stim_duration_us(self) -> int:
        """ Duration of the LAST STIM in the stim plan in microseconds (us). """
        return self._last_stim_duration_us

    def run(self, **kwargs):
        """ Runs the wrapped stim plan. """
        self._stim_plan.run(**kwargs)

    @abstractmethod
    def stop(self):
        """ Interrupt all running stims. """
        ...

from .silent_encoding import SilentEncoding
from .rate_encoding   import RateEncoding, ContinuousRateEncoding
from .burst_encoding  import BurstEncoding
from .numpy_encoding  import NumpyEncoding