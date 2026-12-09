from __future__ import annotations
from typing import TypedDict
from pathlib import Path
import time

import numpy as np
from   numpy import ndarray

from pydantic import BaseModel

from ..GridworldCollectFoodEnv import GridworldCollectFoodEnv
from ..games    import BaseGame
from ..encoding import (
    ContinuousRateEncoding,
    SilentEncoding,
    BurstEncoding
    )
from ..decoding import CountDecoding
from ..feedback import (
    SilentFeedback,
    RegularFeedback,
    RandomFeedback
    )
from ..config.input_encoding_config import (
    RateEncodingDesign,

    SilentFeedbackDesign,
    RegularFeedbackDesign,
    RandomFeedbackDesign,

    SilentPacingDesign,
    BurstPacingDesign,

    InputEncodingConfig
    )

import cl
from   cl import Neurons, StimDesign, ChannelSet

class TunableRateEncoding:
    """
    A wrapper class that handles parameters for rate encoder that may be optimised.

    Args:
        neurons:          cl.Neurons object.
        encoding_designs: list of RateEncodingDesign, one for each observation.
    """
    def __init__(
        self,
        neurons:          Neurons,
        encoding_designs: list[RateEncodingDesign],
        layout_mapping:   list[int] | None = None,
        ) -> None:
        self.num_obs          = len(encoding_designs)
        self.min_obs          = np.zeros((self.num_obs))
        self.max_obs          = np.zeros((self.num_obs))
        self.min_frequency_hz = np.zeros((self.num_obs))
        self.max_frequency_hz = np.zeros((self.num_obs))
        self.encoders: list[ContinuousRateEncoding] = []
        for i, encoding_design in enumerate(encoding_designs):
            self.encoders.append(
                ContinuousRateEncoding(
                    neurons     = neurons,
                    stim_design = StimDesign(*encoding_design.stim_design),
                    channel_set = ChannelSet(
                        *(
                            [layout_mapping[ch] for ch in encoding_design.channel_set]
                            if layout_mapping
                            else encoding_design.channel_set
                        )
                    ),
                    max_burst_duration_sec = encoding_design.max_burst_duration_sec,
                )
            )
            self.min_obs[i]          = encoding_design.min_obs_value
            self.max_obs[i]          = encoding_design.max_obs_value
            self.min_frequency_hz[i] = encoding_design.frequency_range_hz.min
            self.max_frequency_hz[i] = encoding_design.frequency_range_hz.max

    def step(self, obs: ndarray[tuple[int], np.dtype[np.floating]]) -> list[float]:
        """
        Apply a new frequency to the rate encoder(s) based on observation value(s),
        that is linearly interpolated between min/max_frequency_hz.

        Args:
            obs: current observation as a 1D array
        """
        assert obs.shape == (self.num_obs,), f"expected obs shape {(self.num_obs,)}, received {obs.shape}"
        clipped_obs     = np.clip(obs, self.min_obs, self.max_obs)
        frequency_ratio = (clipped_obs - self.min_obs) / (self.max_obs - self.min_obs)
        obs_frequencies = self.min_frequency_hz + frequency_ratio * (self.max_frequency_hz - self.min_frequency_hz)
        for i, encoder in enumerate(self.encoders):
            encoder.run(frequency_hz=obs_frequencies[i])
        return obs_frequencies.tolist()

class InputEncodingGame(BaseGame[InputEncodingConfig]):
    """
    BNN Game focused on optimising input encoding.
    """

    class Result(BaseModel):
        """ Results of this game. """
        total_reward: float
        """ Total reward achieved through gameplay. """
        positive_reward_ratio: float
        """ Proportion of total actions that are considered to be positive. """
        mean_spiking_ratio: float
        """ Ratio of motor region spike activity for all actions during gameplay relative to baseline. """
        selected_spiking_ratio: float
        """ Ratio of motor region spike activity for the selection action during gameplay relative to baseline. """

    class DataStreamEntry(TypedDict):
        """ An entry for the data stream. """
        state:         str
        """ State of the game (init, running, done). """
        b64_frames:    str
        """ Render of the game frames encoded as a base64 PNG. """
        obs:           list[float]
        """ Observation for this game step. """
        action:        str
        """ Action taken for this game step. """
        encode_freqs:  list[float]
        """ Rate encoding frequencies encoded based on the observation. """
        decode_logits: list[float]
        """ Unnormalised values for decoding actions, where action=argmax(decode_ratio). """
        step_reward:   float
        """ Reward for this game step. """
        total_reward:  float
        """ Cumulative reward for this game run. """
        feedback_name: str
        """ Name of the feedback provided at this step. """
        game_step:     int
        """ Number of steps taken for the game environment. """
        tick_step:     int
        """ Number of steps taken for the tick loop. """

    def run(
        self,
        config          : InputEncodingConfig,
        output_directory: str | Path | None = None,
        layout_mapping  : list[int]  | None = None,
    ) -> InputEncodingGame.Result:
        # Unpack config
        env_config = config.env_config
        trial      = config.trial

        # Init game environment and states
        env             = GridworldCollectFoodEnv(**env_config)
        obs, info       = env.reset(seed=env_config["seed"])
        game_step       = 0
        reward          = 0.0 # Reward given by the game env
        total_reward    = 0.0 # Total cumulative reward during the game
        feedback_reward = 0.0 # Cumulative reward between each instance of feedback
        encode_freqs    = []
        decode_logits   = []
        action_str      = "init"
        terminated      = False
        truncated       = False
        game_state      = "init" # "init" | "running" | "done"
        feedback        = None   # None | one of feedback types
        feedback_name   = "none"
        encoding_active = False  # True if we are delivering encoding and collecting spikes

        # Init render
        b64_frames = self.render(env.render(), show=config.show_render)

        with cl.open() as neurons:
            #
            # Init game infrastructure
            #
            # Init pacer
            self.pacer = self._init_pacer(neurons, trial.pacing_design)

            # Init encoder
            self.encoder = TunableRateEncoding(
                neurons          = neurons,
                encoding_designs = trial.encoding_designs,
                layout_mapping   = layout_mapping
                )

            # Init decoder
            self.decoder = CountDecoding(trial.decoding_design.action_channel_map, layout_mapping=layout_mapping)

            # Init feedbacks
            self.stepwise_positive_feedback = self._init_feedback(neurons, trial.positive_feedback_design, layout_mapping)
            self.stepwise_negative_feedback = self._init_feedback(neurons, trial.negative_feedback_design, layout_mapping)

            # Create data streams
            data_stream = neurons.create_data_stream(name="events")

            # Create recording, only if output_directory is specified
            recording = None
            if output_directory is not None:
                recording = neurons.record(
                    file_suffix         = f"hri_input_encoding_game",
                    file_location       = str(output_directory),
                    attributes          = config.model_dump() | {"layout_mapping": layout_mapping},
                    include_raw_samples = self.include_raw_samples
                    )

            #
            # Control flow that is decoupled from tick.iteration
            # we need this to enable virtual pausing of the tick loop for things like
            # delivering feedback which may take an arbitrary amount of time
            #
            tick_step             = 0                       # Tick counter similar to tick.iteration but decoupled
            pause_until_timestamp = neurons.timestamp() - 1 # Tick loop will skip ticks until this specified timestamp, creating a pause

            #
            # Telemetry
            #
            action_value_per_step = [] # For each step, give 1 if resulted in positive reward, else 0

            #
            # Begin game
            #
            for tick in neurons.loop(
                ticks_per_second   = trial.ticks_per_second,
                stop_after_seconds = config.stop_after_seconds
                ):
                # Calculate pacing timestamp
                # NOTE: each tick has already passed, so we need to work with timestamps in the next tick
                tick_duration_frames = len(tick.frames)
                pacing_timestamp     = tick.analysis.start_timestamp + tick_duration_frames
                print(f"⏱️ {tick.iteration=} {tick_step=} {pacing_timestamp=}")

                if neurons.timestamp() < pause_until_timestamp:
                    # Pause game activity, this may be required for loop decoupled tasks like delivering feedback
                    print(f"  ▸ waiting for feedback")
                    continue

                if feedback:
                    # Reset feedback state, which should have ended based on pause_until_timestamp
                    feedback      = None
                    feedback_name = "none"

                if (tick_step % trial.pacing_design.ticks_per_pacing_stim) == 0:
                    # Run pacing stims
                    self.pacer.run(at_timestamp=pacing_timestamp)

                if tick_step == 0:
                    # Start of game log
                    data_stream.append(pacing_timestamp, InputEncodingGame.DataStreamEntry(
                        state         = game_state, # init
                        game_step     = game_step,
                        tick_step     = tick_step,
                        b64_frames    = b64_frames,
                        obs           = list(obs),
                        action        = action_str,
                        encode_freqs  = encode_freqs,
                        decode_logits = decode_logits,
                        step_reward   = float(reward),
                        total_reward  = total_reward,
                        feedback_name = "none"
                        ))

                if tick_step < trial.baseline_steps:
                    # Handle baseline behaviour
                    if tick.analysis:
                        # Collect baseline spikes for normalisation
                        self.decoder.collect_baseline_spikes(tick.analysis.spikes)
                    print(f"  ▸ baseline")
                    tick_step += 1
                    continue

                if tick.analysis and encoding_active:
                    # Collect spikes for action decoding
                    self.decoder.collect_spikes(tick.analysis.spikes)
                    print("  ▸ 📹 collect spikes")

                if not (tick_step % trial.ticks_per_step) == 0:
                    # We only play the game based on ticks_per_step multiplier
                    print(f"  ▸ non-game tick")
                    tick_step += 1
                    continue

                # Stepping of environment depends on whether we are training.
                # Training:     env step with feedback
                # Not training: env step with encoding
                if encoding_active:
                    # Decode action from collected spikes
                    action, decode_logits = self.decoder.step(timestamp=tick.analysis.start_timestamp)

                    # Advance environment
                    obs, reward, term, trunc, info = env.step(action)
                    game_step       += 1
                    reward           = float(reward)
                    total_reward    += reward
                    feedback_reward += reward
                    terminated       = terminated or term
                    truncated        = truncated  or trunc
                    action_str       = self.decoder.get_action_name(action)
                    game_state       = "running"

                    print(
                        f"  ▸ 🕹️ {game_step=} {obs=}\n"
                        f"  ▸    {decode_logits=} {action_str=}\n"
                        f"  ▸    {reward=} {feedback_reward=} {total_reward=}"
                        )

                    if truncated or terminated:
                        # Stop the game loop and all queued stims if the environment terminates
                        tick.loop.stop()
                        neurons.interrupt(ChannelSet(*range(64)))
                        game_state = "done"

                    # Handle any intermediate (per step) feedback
                    if config.trial.training and (game_step % config.trial.steps_per_feedback) == 0:
                        if feedback_reward > config.trial.positive_reward_threshold:
                            # Positive feedback strictly requires a reward improvement
                            feedback = self.stepwise_positive_feedback
                            action_value_per_step.append(1)
                        else:
                            # Negative feedback
                            feedback = self.stepwise_negative_feedback
                            action_value_per_step.append(0)
                        feedback_name = feedback.name

                        # Give feedback that is set from last step
                        neurons.interrupt(ChannelSet(*range(64)))
                        feedback.run()
                        pause_until_timestamp = neurons.timestamp() + feedback.duration_frames
                        encoding_active       = False
                        feedback_reward       = 0.0
                        print(f"  ▸ 🍒 giving {feedback_name=}")

                # Encode the new observation as stims
                if not (feedback or truncated or terminated):
                    encode_freqs    = self.encoder.step(obs)
                    encoding_active = True
                    print(f"  ▸ 👾 encoding {encode_freqs=}")

                # Update environment render
                b64_frames = self.render(env.render(), show=config.show_render)

                # Log to data stream
                print(f"  ▸ 🗒️ write data stream log")
                data_stream.append(pacing_timestamp, InputEncodingGame.DataStreamEntry(
                    state         = game_state,
                    game_step     = game_step,
                    tick_step     = tick_step,
                    b64_frames    = b64_frames,
                    obs           = list(obs),
                    action        = action_str,
                    encode_freqs  = encode_freqs,
                    decode_logits = decode_logits,
                    step_reward   = reward,
                    total_reward  = total_reward,
                    feedback_name = feedback_name
                    ))

                tick_step += 1

            if recording:
                recording.stop()

        # Post game rest
        if trial.post_game_rest_secs > 0:
            print(f"💤 resting for {trial.post_game_rest_secs}")
            time.sleep(trial.post_game_rest_secs)

        # Get telemetry data
        decoder_telemetry     = self.decoder.get_telemetry()
        positive_reward_ratio = float(np.mean(action_value_per_step))

        return self.Result(
            total_reward          = total_reward,
            positive_reward_ratio = positive_reward_ratio,
            **decoder_telemetry.model_dump()
            )

    def _init_feedback(
        self,
        neurons       : Neurons,
        config        : SilentFeedbackDesign | RegularFeedbackDesign | RandomFeedbackDesign,
        layout_mapping: list[int] | None = None,
        ) -> SilentFeedback | RegularFeedback | RandomFeedback:
        """ Instantiates feedback classes based on configuration. """
        if isinstance(config, SilentFeedbackDesign):
            feedback = SilentFeedback(
                neurons      = neurons,
                duration_sec = config.duration_sec
                )
        elif isinstance(config, RegularFeedbackDesign):
            mapped_channels = [layout_mapping[ch] for ch in config.channel_set] if layout_mapping else config.channel_set
            feedback = RegularFeedback(
                neurons            = neurons,
                channel_set        = ChannelSet(*mapped_channels),
                stim_design        = StimDesign(*config.stim_design),
                burst_duration_sec = config.burst_duration_sec,
                burst_frequency_hz = config.burst_frequency_hz,
                burst_period_hz    = config.burst_period_hz,
                duration_sec       = config.duration_sec
                )
        elif isinstance(config, RandomFeedbackDesign):
            mapped_channels: list = [layout_mapping[ch] for ch in config.channel_set] if layout_mapping else config.channel_set
            feedback = RandomFeedback(
                neurons             = neurons,
                channel_set         = mapped_channels,
                stim_design         = StimDesign(*config.stim_design),
                frequency_range_hz  = config.frequency_range_hz,
                channel_probability = config.channel_probability,
                duration_sec        = config.duration_sec
                )
        else:
            raise ValueError("unsupported feedback type")
        return feedback

    def _init_pacer(
        self,
        neurons: Neurons,
        config:  SilentPacingDesign | BurstPacingDesign,
        ) -> SilentEncoding | BurstEncoding:
        """ Instantiate pacing stims based on configuration. """
        if isinstance(config, SilentPacingDesign):
            pacer = SilentEncoding(neurons)
        elif isinstance(config, BurstPacingDesign):
            pacer = BurstEncoding(
                neurons            = neurons,
                channel_set        = ChannelSet(*config.channel_set),
                stim_design        = StimDesign(*config.stim_design),
                burst_duration_sec = config.burst_duration_sec,
                burst_frequency_hz = config.burst_frequency_hz,
                burst_period_hz    = 1., # Does not matter since num_periods==1
                num_periods        = 1,  # Called on-demand by application loop
                )
        else:
            raise TypeError("unsupported pacing type")
        return pacer
