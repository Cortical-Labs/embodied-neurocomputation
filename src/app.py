"""Run the gridworld game as a CL-API application."""
import json
from math import ceil
from typing import override

from cl.app import BaseApplication, BaseApplicationConfig, OutputType, RunSummary

from .config import InputEncodingConfig
from .games.input_encoding_game import InputEncodingGame
from .run_summary import format_run_summary


class Config(InputEncodingConfig, BaseApplicationConfig):
    """Combine the game configuration with the CL-API application configuration."""

    @override
    def estimate_duration_s(self) -> float:
        """Estimate a full game for each configured episode, including rests."""
        trial          = self.trial
        max_steps      = self.env_config.get("max_steps", 200)
        baseline_ticks = ceil(trial.baseline_steps / trial.ticks_per_step) * trial.ticks_per_step
        game_secs      = (baseline_ticks + 1 + max_steps * trial.ticks_per_step) / trial.ticks_per_second

        if trial.training:
            feedback_secs = max(
                trial.positive_feedback_design.duration_sec,
                trial.negative_feedback_design.duration_sec,
            )
            game_secs += ceil(max_steps / trial.steps_per_feedback) * feedback_secs

        if self.stop_after_seconds is not None:
            game_secs = min(game_secs, self.stop_after_seconds)

        return self.num_episodes * (game_secs + trial.post_game_rest_secs)


class Application(BaseApplication[Config]):
    """Run the configured episodes and summarize their performance."""

    @override
    def run(self, config, output_directory) -> RunSummary:
        """Run each episode, aggregate its metrics, and return a Markdown report."""
        assert config.num_episodes > 0, "Require at least one episode per trial."

        episode_results = []
        for _ in range(config.num_episodes):
            with InputEncodingGame() as game:
                episode_results.append(
                    game.run(config.model_copy(deep=True), output_directory=output_directory)
                )

        metrics = (
            "total_reward",
            "positive_reward_ratio",
            "mean_spiking_ratio",
            "selected_spiking_ratio",
        )
        if len(episode_results) == 1:
            aggregate_result = {
                metric: getattr(episode_results[0], metric)
                for metric in metrics
            }
        else:
            aggregate_result = {
                metric: 0.4 * getattr(episode_results[-2], metric) + 0.6 * getattr(episode_results[-1], metric)
                for metric in metrics
            }

        return RunSummary(
            type    = OutputType.MARKDOWN,
            content = format_run_summary(
                [json.loads(result.model_dump_json()) for result in episode_results],
                aggregate_result,
                output_directory,
            ),
        )

    @staticmethod
    @override
    def config_class():
        """Return the configuration model used by the application runner."""
        return Config
