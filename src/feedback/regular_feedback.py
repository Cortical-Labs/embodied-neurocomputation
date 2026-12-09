import math

from cl import Neurons, ChannelSet, StimDesign

from ..encoding import BurstEncoding
from ..feedback import BaseFeedback

class RegularFeedback(BaseFeedback):
    """
    Provides regular feedback in the form of a series of burst stims. This is basically a
    wrapper for BurstEncoding.

    Args:
        neurons:            neurons object.
        stim_design:        stim design to use for all stims.
        channel_set:        channels to stimulate on.
        burst_duration_sec: duration of one burst of stims.
        burst_frequency_hz: frequency of stims within one burst of stims.
        burst_period_hz:    frequency to repeat bursts of stims.
        duration_sec:       total duration of this feedback in secs (we want to end
                            on a burst, so we may be slightly over the time).
    """
    def __init__(
        self,
        neurons: Neurons,
        channel_set:        ChannelSet,
        stim_design:        StimDesign,
        burst_duration_sec: float,
        burst_frequency_hz: float,
        burst_period_hz:    float,
        duration_sec:       float
        ):
        super().__init__(neurons)
        num_periods = math.ceil(duration_sec * burst_period_hz) + 1 # +1 is to finish on a burst
        self.burst_encoder = BurstEncoding(
            neurons            = neurons,
            channel_set        = channel_set,
            stim_design        = stim_design,
            burst_duration_sec = burst_duration_sec,
            burst_frequency_hz = burst_frequency_hz,
            burst_period_hz    = burst_period_hz,
            num_periods        = num_periods
            )
        self._last_stim_duration_us = self.burst_encoder.last_stim_duration_us
        self._duration_us           = self.burst_encoder.duration_us
        self.name                   = f"regular-feedback-{burst_frequency_hz}_hz-{burst_duration_sec:.2f}_sec-x{num_periods}"

    def run(self, **kwargs):
        self.burst_encoder.run(**kwargs)

    def stop(self):
        self.burst_encoder.stop()