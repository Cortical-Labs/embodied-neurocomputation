from typing import Annotated, Tuple

from pydantic import (
    Field,
    NonNegativeFloat,
    PositiveFloat,
    NonNegativeInt,
    PositiveInt
    )

from cl.app.model import (
    ChannelList,
    FrozenBaseModel,
    StimFrequencyHz,
    StimFrequencyRangeHzModel,
    )

from . import BaseConfig, ActionChannelMap

class RateEncodingDesign(FrozenBaseModel):
    """ Configuration for rate encoding for a single observation. """
    stim_design:            Tuple[int, float, int, float]
    """ Specifies stim parameters such as (pulse_width_us, current_uA). """
    channel_set:            ChannelList
    """ Channels used for encoding. """
    max_burst_duration_sec: PositiveFloat
    """ Max duration of stims in secs, which should be slightly longer than typical calls to env.step(). """
    min_obs_value:          float
    """ Minimum allowable observation value. """
    max_obs_value:          float
    """ Maximum allowable observation value. """
    frequency_range_hz:     StimFrequencyRangeHzModel

class CountDecodingDesign(FrozenBaseModel):
    """ Configuration for a basic count based spike to action decoding. """
    action_channel_map: list[ActionChannelMap]
    """ Maps actions (list index) to a channel list indicating which actions spike should be assigned against. """

class SilentFeedbackDesign(FrozenBaseModel):
    """ Configuration for silent feedback (i.e. do nothing). """
    duration_sec: PositiveFloat
    """ Total duration of this feedback in secs. """

class RegularFeedbackDesign(FrozenBaseModel):
    """ Feedback involving regular bursts of stims. """
    stim_design:            Tuple[int, float, int, float]
    """ Specifies stim parameters such as (pulse_width_us, current_uA). """
    channel_set:            ChannelList
    """ Channels used for encoding. """
    burst_frequency_hz:     StimFrequencyHz
    """ Frequency of stims within one burst of stims. """
    burst_duration_sec:     PositiveFloat
    """ Duration of one burst of stims in secs. """
    burst_period_hz:        StimFrequencyHz
    """ Frequency to repeat bursts of stims. """
    duration_sec:           PositiveFloat
    """ Total duration of this feedback in secs. """

class RandomFeedbackDesign(FrozenBaseModel):
    """ Feedback that is both temporally and spatially random. """
    stim_design:            Tuple[int, float, int, float]
    """ Specifies stim parameters such as (pulse_width_us, current_uA). """
    channel_set:            ChannelList
    """ Channels used for encoding. """
    frequency_range_hz:     StimFrequencyRangeHzModel
    """ Randonly select temporal steps based on this range. """
    channel_probability:    PositiveFloat
    """ Probability of a channel to fire at each temporal step. """
    duration_sec:           PositiveFloat
    """ Total duration of this feedback in secs. """
    random_seed:            PositiveInt = 42
    """ Seed for the random number generator. """

class SilentPacingDesign(FrozenBaseModel):
    """ Configuration for silent pacing. """
    ticks_per_pacing_stim: int
    """ Number of ticks to elapse between pacing stims. """

class BurstPacingDesign(FrozenBaseModel):
    """ Configuration for burst pacing. """
    ticks_per_pacing_stim: int
    """ Number of ticks to elapse between pacing stims. """
    burst_frequency_hz:   StimFrequencyHz
    """ Frequency within one stim burst. """
    burst_duration_sec:   PositiveFloat
    """ Duration of one stim burst. """
    channel_set:          ChannelList
    """ Stim channels. """
    stim_design:          Tuple[int, float, int, float]
    """ Stim design as pulse_width_us_1, current_uA_1, pulse_width_us_2, current_uA_2. """

class InputEncodingTrial(FrozenBaseModel):
    """ Configuration for one optimiser trial. """
    baseline_steps:             NonNegativeInt
    """ Number of game loop steps to use as baseline measurement. """
    ticks_per_step:             PositiveInt
    """ Number of ticks to elapse between steps of the environment. """
    ticks_per_second:           PositiveFloat
    """ Rate to advance ticks in the neuron loop. """
    pacing_design:              SilentPacingDesign | BurstPacingDesign
    """ Use this configuration for pacing stims. """
    encoding_designs:           list[RateEncodingDesign]
    """ Encoding configuration. """
    decoding_design:            CountDecodingDesign
    """ Decoding configuration. """
    training:                   bool
    """ If True, deliver feedback during gameplay. """
    steps_per_feedback:         int   = 1
    """ How many gameplay steps between feedback during training. """
    positive_reward_threshold:  float = 0.
    """ Deliver positive feedback if reward per environment step is above this level. """
    positive_feedback_design:   SilentFeedbackDesign | RegularFeedbackDesign | RandomFeedbackDesign
    """ Use this feedback as positive feedback. """
    negative_feedback_design:   SilentFeedbackDesign | RegularFeedbackDesign | RandomFeedbackDesign
    """ Use this feedback as negative feedback. """
    post_game_rest_secs:        NonNegativeFloat = 0
    """ Number of seconds to rest after a game. """

class InputEncodingConfig(BaseConfig):
    """ Configuration for the Input Encoding Game. """
    trial: InputEncodingTrial
    """ Configuration for one trial (run) of the game. """
    num_episodes: int = 1
    """ Number of episodes to run this trial. """
    trial_id: Annotated[int | str | None, Field(json_schema_extra={"required": False})] = None
    """ (Optional) Unique identifier. """
