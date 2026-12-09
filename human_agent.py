#!/usr/bin/env python
"""Play the gridworld environment with keyboard controls."""

import argparse
import time

import matplotlib.pyplot as plt

from src.GridworldCollectFoodEnv import GridworldCollectFoodEnv

LAYOUTS = {
    "example_1": [
        "##########",
        "#A.#.....#",
        "#..###.###",
        "#......F.#",
        "##########",
    ],
    "example_2": [
        "#################",
        "#A..#......#.F..#",
        "#..##......#....#",
        "#......#........#",
        "#...#...#.......#",
        "#...#...........#",
        "#################",
    ],
    "example_3": [
        "##########",
        "#.#......#",
        "#.A...##.#",
        "##.......#",
        "#..#..#..#",
        "#...#....#",
        "#....#..##",
        "###..#F..#",
        "#........#",
        "##########",
    ],
    "lvl_01": [
        "######",
        "# A  #",
        "#    #",
        "#  F #",
        "#    #",
        "######",
    ],
}


def human_play(
    env          : GridworldCollectFoodEnv,
    fps          : int   = 10,
    sleep        : float = 0.05,
    keymap       : dict[str, int]    | None = None,
    reset_options: dict[str, object] | None = None,
) -> None:
    """Play an RGB-rendered environment with arrow keys, R to reset, and Q to quit."""
    if env.render_mode != "rgb_array":
        raise ValueError("Set render_mode='rgb_array' when creating the env for human_play().")

    if env.action_mode == "cardinal":
        action_keymap = dict(env.human_action_map_cardinal)
    else:
        action_keymap = dict(env.human_action_map_heading)

    if keymap is not None:
        action_keymap.update(keymap)

    total_reward = 0
    env.reset(options=reset_options)
    env.print_obs(total_reward)

    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    image   = ax.imshow(env.render())
    ax.set_axis_off()
    plt.tight_layout()
    if fig.canvas.manager is not None and hasattr(fig.canvas.manager, "set_window_title"):
        fig.canvas.manager.set_window_title("GridworldCollectFoodEnv")

    terminated = False
    truncated  = False

    def on_key(event):
        nonlocal terminated, truncated, total_reward
        if event.key is None:
            return
        key = event.key.lower()
        if key in ("q", "escape"):
            plt.close(fig)
            terminated = True
            truncated  = True
        elif key == "r":
            env.reset(options=reset_options)
            image.set_data(env.render())
            fig.canvas.draw()
        elif key in action_keymap:
            action                    = action_keymap[key]
            _, reward, term, trunc, _ = env.step(action)
            total_reward              += reward
            env.print_obs(reward, total_reward)
            terminated = terminated or term
            truncated  = truncated or trunc
            image.set_data(env.render())
            fig.canvas.draw()

    callback_id = fig.canvas.mpl_connect("key_press_event", on_key)

    try:
        while not (terminated or truncated):
            plt.pause(1.0 / max(1, fps))
            time.sleep(max(0.0, sleep))
    finally:
        try:
            fig.canvas.mpl_disconnect(callback_id)
        except Exception:
            pass
        plt.ioff()
        plt.show()
        env.close()


def main() -> None:
    """Parse options and launch the selected gridworld layout."""
    parser = argparse.ArgumentParser(description="Play the gridworld with keyboard controls.")
    parser.add_argument(
        "--layout",
        choices = LAYOUTS,
        default = "lvl_01",
        metavar = "name",
        help    = "layout to play (default: lvl_01)",
    )
    parser.add_argument("--seed",      type=int, default=123, help="random seed (default: 123)")
    parser.add_argument("--max-steps", type=int, default=30,  help="step limit (default: 30)")
    args = parser.parse_args()

    env  = GridworldCollectFoodEnv(
        render_mode = "rgb_array",
        seed        = args.seed,
        layout      = LAYOUTS[args.layout],
        max_steps   = args.max_steps,
    )
    human_play(env, fps=12, sleep=0.05)


if __name__ == "__main__":
    main()
