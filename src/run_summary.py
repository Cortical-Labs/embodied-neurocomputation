"""Format episode performance as a Markdown report and reward chart."""
import json
from math import isfinite
from pathlib import Path
from typing import Any


def format_run_summary(
    episode_results : list[dict[str, Any]],
    aggregate_result: dict[str, float],
    output_directory: str | Path | None,
) -> str:
    """Build a report with trial metrics and per-episode scores."""
    image = None
    if output_directory is not None:
        image_path = Path(output_directory) / "episode_rewards.png"
        _write_reward_chart(image_path, episode_results)
        _write_episode_results(Path(output_directory) / "results_by_episode.json", episode_results)
        image = image_path.name

    lines = [
        "# Gridworld Navigation Run",
        "",
        "## Trial result",
        "",
        "| Metric | Aggregate result |",
        "| :--- | ---: |",
        f"| Total reward | {_number(aggregate_result['total_reward'])} |",
        f"| Positive reward ratio | {_number(aggregate_result['positive_reward_ratio'])} |",
        f"| Mean spiking ratio | {_number(aggregate_result['mean_spiking_ratio'])} |",
        f"| Selected spiking ratio | {_number(aggregate_result['selected_spiking_ratio'])} |",
        "",
        "## Episode performance",
        "",
        "| Episode | Total reward | Positive reward ratio | Mean spiking ratio | Selected spiking ratio |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]

    for episode_number, result in enumerate(episode_results, start=1):
        lines.append(
            f"| {episode_number} | {_number(result['total_reward'])} | "
            f"{_number(result['positive_reward_ratio'])} | {_number(result['mean_spiking_ratio'])} | "
            f"{_number(result['selected_spiking_ratio'])} |"
        )

    if image is not None:
        lines.extend([
            "",
            f"![Total reward by episode]({image})",
        ])

    markdown = "\n".join(lines)
    if output_directory is not None:
        summary_path   = Path(output_directory) / "run_summary.md"
        temporary_path = summary_path.with_name(f".{summary_path.name}.tmp")
        temporary_path.write_text(markdown + "\n", encoding="utf-8")
        temporary_path.replace(summary_path)

    return markdown


def _write_reward_chart(path: Path, episode_results: list[dict[str, Any]]) -> None:
    """Save an opaque, dark-themed total-reward chart."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rewards = [result["total_reward"] for result in episode_results]
    figure  = Figure(figsize=(8, 3.2), dpi=160, facecolor="#111827")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_facecolor("#172033")
    bars = axis.bar(range(1, len(rewards) + 1), rewards, color="#50d5e7")
    axis.axhline(0, color="#94a3b8", linewidth=0.8)
    axis.set(title="Total reward by episode", xlabel="Episode", ylabel="Total reward")
    axis.set_xticks(range(1, len(rewards) + 1))
    axis.tick_params(colors="#dbeafe")
    axis.title.set_color("#f8fafc")
    axis.xaxis.label.set_color("#dbeafe")
    axis.yaxis.label.set_color("#dbeafe")
    axis.grid(axis="y", color="#475569", alpha=0.45)
    for spine in axis.spines.values():
        spine.set_color("#475569")

    for bar, reward in zip(bars, rewards, strict=True):
        axis.annotate(
            _number(reward),
            (bar.get_x() + bar.get_width() / 2, reward),
            xytext     = (0, 4 if reward >= 0 else -4),
            textcoords = "offset points",
            ha         = "center",
            va         = "bottom" if reward >= 0 else "top",
            color      = "#f8fafc",
            fontsize   = 8,
        )

    path.parent.mkdir(parents      = True, exist_ok=True)
    figure.savefig(path, facecolor = figure.get_facecolor(), bbox_inches="tight")
    figure.clear()


def _write_episode_results(path: Path, episode_results: list[dict[str, Any]]) -> None:
    """Save all per-episode metrics without the report's display rounding."""
    results = {
        "results_by_episode": {
            str(episode_number): result
            for episode_number, result in enumerate(episode_results)
        }
    }
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def _number(value: float | None) -> str:
    """Format finite metrics while keeping undefined values explicit."""
    return f"{value:.3f}" if value is not None and isfinite(value) else "—"
