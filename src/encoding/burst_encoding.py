from cl import Neurons, ChannelSet, StimDesign, BurstDesign

from ..encoding import BaseEncoding

class BurstEncoding(BaseEncoding):
    """
    Encodes uniform burst of stims on the specified channels, rate and duration.

    Args:
        neurons:            neurons object.
        stim_design:        stim design to use for all stims.
        channel_set:        channels to stimulate on.
        burst_duration_sec: duration of one burst of stims.
        burst_frequency_hz: frequency of stims within one burst of stims.
        burst_period_hz:    frequency to repeat bursts of stims.
        num_periods:        number of periods to repeat.
    """
    def __init__(
        self,
        neurons:            Neurons,
        channel_set:        ChannelSet,
        stim_design:        StimDesign,
        burst_duration_sec: float,
        burst_frequency_hz: float,
        burst_period_hz:    float,
        num_periods:        int
        ):
        super().__init__(neurons)
        self.channel_set        = channel_set
        self.stim_design        = stim_design
        self.burst_duration_sec = burst_duration_sec
        self.burst_frequency_hz = burst_frequency_hz
        self.burst_period_hz    = burst_period_hz
        self.num_periods        = num_periods
        self.name               = f"burst-{burst_frequency_hz}-{burst_duration_sec}-{burst_period_hz}-{num_periods}"
        self._add_stims()

    def _add_stims(self):
        """
        Add stims to the stim plan.

        Schematic:
            <lead_time_us_0><burst_duration> [ <lead_time_us_n><burst_durations> x num_periods - 1 ]
        """
        burst_count   = int(self.burst_duration_sec * self.burst_frequency_hz)
        burst_design  = BurstDesign(burst_count, self.burst_frequency_hz)
        period_gap_us = max(80, int(round(1_000_000 * (1/self.burst_period_hz - self.burst_duration_sec))/20) * 20)
        duration_us   = 0
        self._stim_plan.channels_to_interrupt = self.channel_set
        for i in range(self.num_periods):
            lead_time_us = 80 if i == 0 else period_gap_us
            self._stim_plan.stim(self.channel_set, self.stim_design, burst_design, lead_time_us=lead_time_us)
            duration_us += (lead_time_us + int(1_000_000 * self.burst_duration_sec))
        self._last_stim_duration_us = self.stim_design.duration_us
        self._duration_us           = duration_us - self._last_stim_duration_us

    def stop(self):
        self.neurons.interrupt(self.channel_set)
