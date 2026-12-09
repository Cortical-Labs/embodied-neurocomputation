import numpy as np
from   numpy import ndarray
from   numpy.random import RandomState

from cl import Neurons, StimDesign

from cl.app.model import StimFrequencyRangeHzModel

from ..encoding import NumpyEncoding
from ..feedback import BaseFeedback

class RandomFeedback(BaseFeedback):
    """
    Provides random feedback both spatially (by selecting a channel based on
    channel_probability) and temporally (by selecting a frequency between
    min/max_frequency_hz). This generates a numpy array mask and uses NumpyEncoding.

    Args:
        neurons:             neurons object.
        channel_set:         channels to stimulate on.
        stim_design:         stim design to use for all stims.
        frequency_range_hz:  frequency range to that determines temporal steps.
        channel_probability: probability of a channel to fire at each temporal step.
        duration_sec:        total duration of this feedback in secs.
        random_seed:         seed for the random number generator (defaults: 42).
    """
    def __init__(
        self,
        neurons:             Neurons,
        channel_set:         list[int],
        stim_design:         StimDesign,
        frequency_range_hz:  StimFrequencyRangeHzModel,
        channel_probability: float,
        duration_sec:        float,
        random_seed:         int = 42
        ):
        super().__init__(neurons)
        self.neurons             = neurons
        self.channel_set         = channel_set
        self.channel_count       = len(channel_set)
        self.min_frequency_hz    = frequency_range_hz.min
        self.max_frequency_hz    = frequency_range_hz.max
        self.frequency_span      = max(frequency_range_hz.span, 0)
        self.step_frequency_hz   = frequency_range_hz.min if self.frequency_span == 0 else neurons.get_frames_per_second()
        self.num_timesteps       = int(duration_sec * self.step_frequency_hz)
        self.channel_probability = channel_probability
        self.stim_design         = stim_design
        self.rng                 = RandomState(random_seed)

        assert 0 <= self.channel_probability <= 1, "channel probability should be between 0 and 1"

        self._generate_encoder()
        self._last_stim_duration_us = self.npy_encoder.last_stim_duration_us
        self._duration_us           = self.npy_encoder.duration_us
        self.name                   = f"random-feedback-{self.min_frequency_hz}_{self.max_frequency_hz}_hz-p_{channel_probability:.2f}-{duration_sec}_secs"

    def _create_stim_mask(self) -> ndarray:
        """ Creates a 2D boolean stim mask of shape (channel_count, timesteps) with stim probability. """
        channel_probabilities = [self.channel_probability, 1 - self.channel_probability]

        if self.frequency_span == 0:
            # When the frequency_span is zero, we only need to randomise the channels
            stim_mask = self.rng.choice(
                [True, False],
                size = (64, self.channel_count),
                p    = channel_probabilities
                )

        else:
            # We randomise both channels and time
            min_step_gap = int(self.step_frequency_hz / self.max_frequency_hz)
            max_step_gap = int(self.step_frequency_hz / self.min_frequency_hz) + 1

            # Now for the pattern, we need to use an iterative approach here, for each timestep.
            # Start by populating the array with all False.
            stim_mask = np.full(
                shape      = (self.channel_count, self.num_timesteps),
                fill_value = False,
                dtype      = np.bool_,
                )

            # We will always stim on the first timestep, following channel_probabilities.
            stim_mask[:, 0] = self.rng.choice(
                [True, False],
                size = (self.channel_count,),
                p    = channel_probabilities
                )
            next_stim_step = self.rng.randint(min_step_gap, max_step_gap)
            while next_stim_step < self.num_timesteps:
                stim_mask[:, next_stim_step] = self.rng.choice(
                    [True, False],
                    size = (self.channel_count,),
                    p    = channel_probabilities
                    )
                next_stim_step += self.rng.randint(min_step_gap, max_step_gap)

        return stim_mask

    def _generate_encoder(self):
        """ Generate a new encoder by creating a new stim mask. """
        self.npy_encoder = NumpyEncoding(
            neurons           = self.neurons,
            stim_mask         = self._create_stim_mask(),
            stim_design       = self.stim_design,
            step_frequency_hz = self.step_frequency_hz,
            mask_channels     = self.channel_set
            )

    def run(self, **kwargs):
        self.npy_encoder.run(**kwargs)
        self._generate_encoder()

    def stop(self):
        self.npy_encoder.stop()
