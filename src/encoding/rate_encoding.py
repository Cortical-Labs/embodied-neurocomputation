from cl import Neurons, ChannelSet, StimDesign, BurstDesign

from ..encoding import BaseEncoding

class ContinuousRateEncoding:
    """
    Rate encoding designed for continuous operation, allowing the frequency to
    be changed on specified channels.

    Args:
        neurons:                neurons object.
        stim_design:            stim design to use for all stims.
        channel_set:            channels to stimulate on.
        max_burst_duration_sec: used to specify number of stims when deriving burst design.
                                this should be large enough so that there are no gaps
                                between calls to run().
    """
    def __init__(
        self,
        neurons:                Neurons,
        stim_design:            StimDesign,
        channel_set:            ChannelSet,
        max_burst_duration_sec: float
        ):
        self.neurons                 = neurons
        self.channel_set             = channel_set
        self.stim_design             = stim_design
        self.max_burst_duration_sec  = max_burst_duration_sec

    def _calc_lead_time_us(self, freq_hz: float, lead_adjust_us: int):
        """
        Calculates the amount of lead_time_us to provide to stim().
        NOTE: Lead time must be evenly divisible by 20 us (we use 40 us to round to the nearest frame).
        NOTE: This will not be needed in the future as bursts will enforce a trailing gap.
        """
        return max(80, int(round(1_000_000/freq_hz/40) * 40) - lead_adjust_us)

    def run(self, frequency_hz: float):
        """ Commence stimulating at the specified frequency. """
        burst_count      = int(self.max_burst_duration_sec * frequency_hz)
        burst_design     = BurstDesign(burst_count, frequency_hz)

        # This will not be needed in the future as bursts will enforce a trailing gap.
        stim_duration_us = self.stim_design.duration_us
        lead_time_us     = self._calc_lead_time_us(frequency_hz, lead_adjust_us=stim_duration_us)

        self.neurons.interrupt_then_stim(self.channel_set, self.stim_design, burst_design, lead_time_us=lead_time_us)

    def stop(self):
        """ Stop stimulating. """
        self.neurons.interrupt(self.channel_set)

class RateEncoding(BaseEncoding):
    """
    Encodes stims at one frequency on the specified channels. If using multiple
    instances of RateEncoding, ensure to use identical stim_design to ensure
    consistent gap when switching.

    Args:
        neurons:                neurons object.
        stim_design:            stim design to use for all stims.
        channel_set:            channels to stimulate on.
        frequency_hz:           frequency to stimulate at.
        max_burst_duration_sec: used to specify number of stims when deriving burst design.
                                this should be large enough so that there are no gaps
                                between calls to run().
    """
    def __init__(
        self,
        neurons:                Neurons,
        stim_design:            StimDesign,
        channel_set:            ChannelSet,
        frequency_hz:           float,
        max_burst_duration_sec: float
        ):
        super().__init__(neurons)
        self.neurons                 = neurons
        self.channel_set             = channel_set
        self.stim_design             = stim_design
        self.frequency_hz            = frequency_hz
        self.max_burst_duration_sec  = max_burst_duration_sec
        self.name                    = f"rate-{self.frequency_hz}"
        self._add_stims()

    def _calc_lead_time_us(self, freq_hz: float, lead_adjust_us: int):
        """
        Calculates the amount of lead_time_us to provide to stim().
        NOTE: Lead time must be evenly divisible by 20 us (we use 40 us to round to the nearest frame).
        NOTE: This will not be needed in the future as bursts will enforce a trailing gap.
        """
        return max(80, int(round(1_000_000/freq_hz/40) * 40) - lead_adjust_us)

    def _add_stims(self):
        """
        Adds a single stim burst based on the given frequency and duration.

        Schematic:
            <interrupt><lead_time_us><max_burst_duration_sec>
            where lead_time_us is the frequency gap of stims
        """
        burst_count      = int(self.max_burst_duration_sec * self.frequency_hz)
        burst_design     = BurstDesign(burst_count, self.frequency_hz)

        # This will not be needed in the future as bursts will enforce a trailing gap.
        # This also assumes that stim_design.duration_us will be the same in the experiment.
        stim_duration_us  = self.stim_design.duration_us
        lead_time_us      = self._calc_lead_time_us(self.frequency_hz, lead_adjust_us=stim_duration_us)
        self._stim_plan.interrupt_then_stim(self.channel_set, self.stim_design, burst_design, lead_time_us=lead_time_us)
        self._duration_us           = int(1_000_000 * burst_count / self.frequency_hz)
        self._last_stim_duration_us = self.stim_design.duration_us

    def stop(self):
        self.neurons.interrupt(self.channel_set)
