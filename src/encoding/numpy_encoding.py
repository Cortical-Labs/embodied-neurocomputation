import warnings
import numpy as np

from cl import Neurons, ChannelSet, StimDesign

from ..custom_typing import BooleanStimMask2D, ChannelBooleanStimMask
from ..constants import EXCLUDED_CHANNELS
from ..encoding import BaseEncoding

class NumpyEncoding(BaseEncoding):
    """
    Creates encoding (as a stim plan) based on a numpy array mask.

    Args:
        neurons:           neurons object.
        stim_mask:         numpy array with shape (channels, timesteps).
        stim_design:       stim design to use for all stims.
        step_frequency_hz: frequency of the timesteps.
        mask_channels:     (optional) if specified, maps array index on the channel dimension to a stim channel.
        excluded_channels: (optional) exclude these channels from stim.
    """
    def __init__(
        self,
        neurons:           Neurons,
        stim_mask:         BooleanStimMask2D,
        stim_design:       StimDesign,
        step_frequency_hz: float,
        mask_channels:     list[int]          = [],
        excluded_channels: list[int]          = EXCLUDED_CHANNELS,
        name:              str                = "numpy"
        ):
        super().__init__(neurons)
        self.stim_mask         = stim_mask
        self.stim_design       = stim_design
        self.step_frequency_hz = step_frequency_hz
        self.channel_map       = { i:ch for i,ch in enumerate(mask_channels) }
        self.excluded_channels = excluded_channels
        self.name              = name
        self._add_stims()

    def _add_stims(self):
        """ Add stims to the stim plan. """
        stim_mask                   = self.stim_mask
        channel_count               = stim_mask.shape[0]
        step_frequency_hz           = self.step_frequency_hz
        duration_us_by_ch           = [] # For all channels
        last_stim_duration_us_by_ch = [] # For all channels
        channels_to_stop            = []
        for channel in range(channel_count):
            if channel in self.excluded_channels:
                continue
            stim_channel = self.channel_map[channel] if channel in self.channel_map else channel
            duration_us, last_stim_duration_us = \
                self._add_channel_stims(
                    stim_mask         = stim_mask[channel],
                    channel_set       = ChannelSet(stim_channel),
                    stim_design       = self.stim_design,
                    step_frequency_hz = step_frequency_hz
                    )
            duration_us_by_ch.append(duration_us)
            last_stim_duration_us_by_ch.append(last_stim_duration_us)
            channels_to_stop.append(stim_channel)
        self._duration_us           = max(duration_us_by_ch)
        self._last_stim_duration_us = max(last_stim_duration_us_by_ch)
        self._channels_to_stop      = channels_to_stop
        return

    def _calc_lead_time_us(self, freq_hz: float, steps: int, lead_adjust_us: int):
        """
        Calculates the amount of lead_time_us to provide to stim().
        NOTE: Lead time must be evenly divisible by 20 us.
        """
        return max(80, int(round(1_000_000*steps/freq_hz/20) * 20 - lead_adjust_us))

    def _add_channel_stims(
        self,
        stim_mask:         ChannelBooleanStimMask,
        channel_set:       ChannelSet,
        stim_design:       StimDesign,
        step_frequency_hz: float,
        ) -> tuple[int, int]:
        """
        Adds stims to an existing stim plan based on a per-channel mask and
        return duration to the last stim and duration of the last stim.

        Schematic (per channel):
            <lead_time_us_0><stim_duration_0><lead_time_us_1><stim_duration_1> ...
        """
        stim_duration_us     = stim_design.duration_us
        stim_positions       = np.flatnonzero(stim_mask)
        leading_steps        = np.diff(stim_positions, prepend=np.array([0]))
        initial_lead_time_us = 80
        duration_us          = 0
        if len(leading_steps) > 60:
            warnings.warn("Stim plans with a large number of ops may not be executed correctly.")
        for steps in leading_steps:
            lead_time_us = self._calc_lead_time_us(
                freq_hz        = step_frequency_hz,
                steps          = steps,
                lead_adjust_us = stim_duration_us
                )
            self._stim_plan.stim(channel_set, stim_design, None, lead_time_us)
            duration_us += lead_time_us + stim_duration_us
        last_stim_duration_us = stim_duration_us
        duration_us          -= (last_stim_duration_us + initial_lead_time_us)
        return duration_us, last_stim_duration_us

    def stop(self):
        self.neurons.interrupt(ChannelSet(*self._channels_to_stop))
