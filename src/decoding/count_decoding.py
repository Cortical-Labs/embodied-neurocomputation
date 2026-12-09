from __future__ import annotations

import numpy as np

from pydantic import BaseModel

from cl import Spike

from ..decoding import BaseDecoding
from ..config   import ActionChannelMap

class CountDecoding(BaseDecoding):
    """
    Decode actions from spikes simply based on the amount of spikes collected within
    channel(s) associated with a particular action.

    Args:
        action_channel_map: Dict of action (key, int) and associated channel mapping (value).
    """

    class Telemetry(BaseModel):
        """ Telemetry data of this decoder, obtain by calling get_telemetry(). """
        mean_spiking_ratio:     float
        """ Mean spiking ratio (relative to baseline) across all actions, averaged across steps. """
        selected_spiking_ratio: float
        """ Spiking ratio (relative to baseline) for the selected action, averaged across steps. """

    channel_action_map: dict[int, int]
    """ One-to-one mapping between a channel (key) and an action (value). """

    def __init__(
        self,
        action_channel_map: list[ActionChannelMap],
        layout_mapping    : list[int] | None = None,
        ) -> None:
        super().__init__()
        self.channel_action_map = {}
        self.action_name_map    = {}
        for action, channel_map in enumerate(action_channel_map):
            action = int(action)
            self.action_name_map[action] = channel_map.name
            for channel in channel_map.channels:
                mapped_channel = layout_mapping[channel] if layout_mapping else channel
                self.channel_action_map[mapped_channel] = action
        num_actions                          = len(action_channel_map)
        self.action_spike_counts             = np.zeros((num_actions,))
        self.num_action_collection_steps     = 0 # Number of collection steps conducted for normalisation
        self.baseline_action_spike_counts    = np.zeros((num_actions,))
        self.num_baseline_collection_steps   = 0 # Number of collection steps conducted for normalisation

        # Telemetery
        self.mean_spiking_ratios     = [] # Mean spiking ratio all actions per step
        self.selected_spiking_ratios = [] # Spiking ratio of the selected action per step

    def collect_baseline_spikes(self, spikes: list[Spike]):
        """ Collect spikes during a baseline period for normalisation. """
        for spike in spikes:
            if hasattr(spike, "channel"):
                spike_channel = spike.channel
            else:
                spike_channel = int(spike["channel"])
            if not spike_channel in self.channel_action_map:
                continue
            action_idx = self.channel_action_map[spike_channel]
            self.baseline_action_spike_counts[action_idx] += 1
        self.num_baseline_collection_steps += 1

    def collect_spikes(self, spikes: list[Spike]):
        """ Collect spikes observed during a game loop. """
        for spike in spikes:
            if hasattr(spike, "channel"):
                spike_channel = spike.channel
            else:
                spike_channel = int(spike["channel"])
            if not spike_channel in self.channel_action_map:
                continue
            action_idx = self.channel_action_map[spike_channel]
            self.action_spike_counts[action_idx] += 1
        self.num_action_collection_steps += 1

    def step(self, timestamp: int) -> tuple[int, list[float]]:
        """ Decode an action as simply the action that has received the most spikes relative to baseline. """
        spike_counts_per_step    = self.action_spike_counts / max(self.num_action_collection_steps, 1)
        baseline_counts_per_step = self.baseline_action_spike_counts / max(self.num_baseline_collection_steps, 1)
        spiking_ratio            = (spike_counts_per_step + 1) / (baseline_counts_per_step + 1) # Add 1 to top and bottom to prevent divide by zero error
        action                   = np.argmax(spiking_ratio).item()

        # Add to telemetry
        self.selected_spiking_ratios.append(spiking_ratio[action].item())
        self.mean_spiking_ratios.append(spiking_ratio.mean().item())

        # Reset counts
        self.action_spike_counts         = np.zeros(spike_counts_per_step.shape)
        self.num_action_collection_steps = 0
        return action, spiking_ratio.tolist()

    def get_action_name(self, action: int) -> str:
        if action in self.action_name_map:
            return self.action_name_map[action]
        else:
            return super().get_action_name(action)

    def get_telemetry(self) -> CountDecoding.Telemetry:
        """ Returns telemetry data. """
        return self.Telemetry(
            mean_spiking_ratio     = np.nan_to_num(np.nanmean(self.mean_spiking_ratios),     nan=0.0, posinf=0.0, neginf=0.0).item(),     # If either of these are NaN
            selected_spiking_ratio = np.nan_to_num(np.nanmean(self.selected_spiking_ratios), nan=0.0, posinf=0.0, neginf=0.0).item()  # due to zero baseline activity, then fill with zero
            )
