#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Gymnasium gridworld for collecting repeatedly respawning food."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any, Final, Literal, TypeAlias

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

ActionMode: TypeAlias = Literal["cardinal", "heading"]
RenderMode: TypeAlias = Literal["human", "rgb_array"]
Position: TypeAlias = tuple[int, int]
Observation: TypeAlias = NDArray[np.float32]
Info: TypeAlias = dict[str, Any]


class GridworldCollectFoodEnv(gym.Env[Observation, int]):
    """A 2D gridworld with obstacles, odor sensing, and respawning food.

    The environment supports two action modes:

    - ``"cardinal"``: ``0=left``, ``1=right``, ``2=up``, ``3=down``.
    - ``"heading"``: ``0=move forward``, ``1=turn left``,
      ``2=turn right``. The initial heading is up.

    Reaching the food adds ``goal_reward`` and places new food at another
    reachable cell; it does not terminate the episode. Episodes are truncated
    after ``max_steps``.

    Observations encode the direction of the strongest odor among adjacent free
    cells:

    - With ``odor_simple=True``, the observation has shape ``(1,)`` and contains
      ``-1`` for left, ``0`` for forward, and ``1`` for right or backward,
      relative to the current heading.
    - With ``odor_simple=False``, the observation has shape ``(2,)`` and contains
      ``[sin(theta), cos(theta)]`` for the absolute odor direction, where zero
      radians points upward and positive angles rotate clockwise.

    The odor field is ``exp(-odor_decay * distance)`` over shortest-path distance
    from the food. Obstacles and unreachable cells have odor value ``-0.2``.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    _CARDINAL_DIRECTIONS: Final[tuple[Position, ...]] = (
        (-1, 0),  # left
        (1, 0),  # right
        (0, -1),  # up
        (0, 1),  # down
    )
    _HEADING_DIRECTIONS: Final[tuple[Position, ...]] = (
        (0, -1),  # up
        (1, 0),  # right
        (0, 1),  # down
        (-1, 0),  # left
    )
    _OBSTACLE_ODOR: Final[float] = -0.2

    human_action_map_cardinal: Final[dict[str, int]] = {
        "left": 0,
        "right": 1,
        "up": 2,
        "down": 3,
    }
    human_action_map_heading: Final[dict[str, int]] = {
        "up": 0,
        "left": 1,
        "right": 2,
    }

    def __init__(
        self,
        grid_size: tuple[int, int] = (10, 10),
        n_obstacles: int = 12,
        step_penalty: float = -0.0,
        collision_penalty: float = -0.2,
        goal_reward: float = 2.0,
        max_steps: int = 200,
        seed: int | None = None,
        render_mode: RenderMode | None = "rgb_array",
        render_odor: bool = True,
        layout: Sequence[str] | None = None,
        visual_cell_size: int = 50,
        odor_simple: bool = True,
        odor_decay: float = 0.3,
        action_mode: ActionMode = "heading",
    ) -> None:
        """Initialize the environment.

        Args:
            grid_size: Grid width and height. Each dimension must be at least 5.
                This value is replaced by the layout dimensions when ``layout`` is
                supplied.
            n_obstacles: Number of randomly sampled interior obstacles. Border
                cells are added as obstacles for randomly generated layouts.
            step_penalty: Reward added on every step.
            collision_penalty: Additional reward for a blocked movement attempt.
            goal_reward: Additional reward for reaching the food.
            max_steps: Number of steps after which an episode is truncated.
            seed: Initial seed for random placement.
            render_mode: ``None``, ``"human"``, or ``"rgb_array"``.
            render_odor: Whether RGB rendering should show the odor field.
            layout: Optional fixed ASCII layout. ``#`` denotes an obstacle, ``A``
                the agent, and ``F`` the food. Other characters are free cells.
                Rows must have equal length.
            visual_cell_size: Width and height, in pixels, of each rendered cell.
            odor_simple: Select the one-dimensional relative odor observation
                instead of the two-dimensional relative direction observation.
            odor_decay: Positive exponential decay coefficient for odor strength.
            action_mode: ``"cardinal"`` or ``"heading"``.

        Raises:
            ValueError: If an argument is invalid or the layout has no usable cells.
        """
        super().__init__()

        self.grid_w, self.grid_h = map(int, grid_size)
        if self.grid_w < 5 or self.grid_h < 5:
            raise ValueError("grid_size must be at least (5, 5)")
        if n_obstacles < 0:
            raise ValueError("n_obstacles must be nonnegative")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if visual_cell_size <= 0:
            raise ValueError("visual_cell_size must be positive")
        if odor_decay <= 0.0:
            raise ValueError("odor_decay must be positive")
        if action_mode not in ("cardinal", "heading"):
            raise ValueError("action_mode must be 'cardinal' or 'heading'")
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'")

        self.n_obstacles = int(n_obstacles)
        self.step_penalty = float(step_penalty)
        self.collision_penalty = float(collision_penalty)
        self.goal_reward = float(goal_reward)
        self.max_steps = int(max_steps)
        self.action_mode: ActionMode = action_mode
        self.odor_simple = bool(odor_simple)
        self.odor_decay = float(odor_decay)
        self.render_mode = render_mode
        self.render_odor = bool(render_odor)
        self.visual_cell_size = int(visual_cell_size)

        self.action_space = spaces.Discrete(4 if action_mode == "cardinal" else 3)
        obs_size = 1 if self.odor_simple else 2
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_size,),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng(seed)
        self._init_layout = tuple(layout) if layout is not None else None

        self.agent_pos: NDArray[np.int_] = np.full(2, -1, dtype=int)
        self.food_pos: NDArray[np.int_] = np.full(2, -1, dtype=int)
        self.obstacles: set[Position] = set()
        self.agent_dir = 0
        self._step_count = 0
        self._odor_map: NDArray[np.float32] = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)

        if self._init_layout is not None:
            self._apply_layout(self._init_layout, allow_resize=True)

    def seed(self, seed: int | None = None) -> list[int]:
        """Reseed the environment's placement generator.

        This method is retained for compatibility. New code should normally pass
        ``seed`` to :meth:`reset`.

        Args:
            seed: Seed for NumPy's random generator.

        Returns:
            A one-element list containing the effective seed. When ``seed`` is
            ``None``, a new seed is generated.
        """
        if seed is None:
            seed = int(np.random.SeedSequence().entropy)
        self._rng = np.random.default_rng(seed)
        return [seed]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, Info]:
        """Reset the environment and return the initial observation.

        ``options`` may contain a per-episode ``"layout"`` entry. That layout
        overrides the constructor layout for the current reset.

        Args:
            seed: Optional seed for this reset.
            options: Optional reset settings. ``options["layout"]`` must be a
                sequence of equal-length strings when present.

        Returns:
            A pair ``(observation, info)``. ``info`` is currently empty.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._step_count = 0
        self.agent_dir = 0

        episode_layout = options.get("layout") if options else None
        if episode_layout is not None:
            self._apply_layout(episode_layout, allow_resize=True)
        elif self._init_layout is not None:
            self._apply_layout(self._init_layout, allow_resize=True)
        else:
            self._place_entities_random()

        if self._is_blocked(self._as_position(self.agent_pos)):
            self.agent_pos = np.asarray(self._sample_empty_cell(), dtype=int)
        if self._is_blocked(self._as_position(self.food_pos)) or np.array_equal(self.food_pos, self.agent_pos):
            self._place_random_food()
        else:
            self._ensure_food_reachable()
            self._compute_odor_map()

        observation = self._get_obs()
        if self.render_mode == "human":
            self.render()
        return observation, {}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, Info]:
        """Advance the environment by one step.

        In addition to the configured step, collision, and goal rewards, movement
        receives the change in odor strength. In heading mode, turning in place
        receives the change in odor immediately in front of the old versus new
        heading.

        Args:
            action: An action contained in :attr:`action_space`.

        Returns:
            ``(observation, reward, terminated, truncated, info)``. ``terminated``
            is always ``False``; ``truncated`` becomes ``True`` at ``max_steps``.

        Raises:
            ValueError: If ``action`` is outside the action space.
        """
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")

        self._step_count += 1
        action = int(action)
        reward = self.step_penalty
        old_pos = self.agent_pos.copy()
        old_dir = self.agent_dir
        attempted_move = False

        if self.action_mode == "cardinal":
            dx, dy = self._CARDINAL_DIRECTIONS[action]
            target = old_pos + np.array((dx, dy), dtype=int)
            attempted_move = True
        elif action == 0:
            dx, dy = self._HEADING_DIRECTIONS[self.agent_dir]
            target = old_pos + np.array((dx, dy), dtype=int)
            attempted_move = True
        else:
            self.agent_dir = (self.agent_dir + (-1 if action == 1 else 1)) % 4
            target = old_pos.copy()

        target_position = self._as_position(target)
        if attempted_move and self._is_blocked(target_position):
            reward += self.collision_penalty
        else:
            self.agent_pos = target

        if np.array_equal(self.agent_pos, self.food_pos):
            reward += self.goal_reward
            self._place_random_food()
        elif attempted_move:
            reward += self._odor_at(self._as_position(self.agent_pos)) - self._odor_at(self._as_position(old_pos))
        elif self.action_mode == "heading":
            old_front = self._offset(old_pos, self._HEADING_DIRECTIONS[old_dir])
            new_front = self._offset(old_pos, self._HEADING_DIRECTIONS[self.agent_dir])
            reward += self._odor_at(new_front) - self._odor_at(old_front)

        truncated = self._step_count >= self.max_steps
        observation = self._get_obs()
        info: Info = {}

        if self.render_mode == "human":
            self.render()
        if truncated:
            info["final_observation"] = observation.copy()

        return observation, float(reward), False, truncated, info

    def _sample_empty_cell(self) -> Position:
        """Sample a free cell not currently occupied by agent or food.

        Raises:
            RuntimeError: If no suitable cell exists.
        """
        occupied = {self._as_position(self.agent_pos), self._as_position(self.food_pos)}
        candidates = [(x, y) for y in range(self.grid_h) for x in range(self.grid_w) if (x, y) not in self.obstacles and (x, y) not in occupied]
        if not candidates:
            raise RuntimeError("the grid contains no empty cell")
        return candidates[int(self._rng.integers(len(candidates)))]

    def _compute_odor_map(self) -> None:
        """Recompute shortest-path odor strengths for the current food position."""
        _, distances = self._get_reachable(self._as_position(self.food_pos))
        odor = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        reachable = np.isfinite(distances)
        odor[reachable] = np.exp(-self.odor_decay * distances[reachable]).astype(np.float32)
        for x, y in self.obstacles:
            if self._in_bounds((x, y)):
                odor[y, x] = self._OBSTACLE_ODOR
        self._odor_map = odor

    def _get_reachable(self, start: Position) -> tuple[set[Position], NDArray[np.float32]]:
        """Return free cells reachable from ``start`` and their BFS distances.

        Args:
            start: In-bounds, non-obstacle coordinate from which to search.

        Returns:
            A set of reachable coordinates and a ``(grid_h, grid_w)`` float32
            array. Unreachable cells contain positive infinity.

        Raises:
            ValueError: If ``start`` is outside the grid or blocked.
        """
        if self._is_blocked(start):
            raise ValueError(f"BFS start cell is blocked or out of bounds: {start}")

        queue: deque[Position] = deque([start])
        visited = {start}
        distances = np.full((self.grid_h, self.grid_w), np.inf, dtype=np.float32)
        distances[start[1], start[0]] = 0.0

        while queue:
            x, y = queue.popleft()
            for dx, dy in self._CARDINAL_DIRECTIONS:
                neighbor = (x + dx, y + dy)
                if self._is_blocked(neighbor) or neighbor in visited:
                    continue
                visited.add(neighbor)
                queue.append(neighbor)
                distances[neighbor[1], neighbor[0]] = distances[y, x] + 1.0

        return visited, distances

    def _place_random_food(self) -> None:
        """Place food uniformly among cells reachable from the agent."""
        reachable, _ = self._get_reachable(self._as_position(self.agent_pos))
        candidates = tuple(reachable - {self._as_position(self.agent_pos)})
        if not candidates:
            raise RuntimeError("no reachable cell is available for food")
        self.food_pos = np.asarray(candidates[int(self._rng.integers(len(candidates)))], dtype=int)
        self._compute_odor_map()

    def _ensure_food_reachable(self) -> None:
        """Replace layout food when it is unreachable from the agent."""
        reachable, _ = self._get_reachable(self._as_position(self.agent_pos))
        if self._as_position(self.food_pos) not in reachable:
            self._place_random_food()

    def _place_entities_random(self) -> None:
        """Generate random border obstacles, an agent, and reachable food."""
        interior = [(x, y) for y in range(1, self.grid_h - 1) for x in range(1, self.grid_w - 1)]
        max_obstacles = max(0, len(interior) - 2)
        obstacle_count = min(self.n_obstacles, max_obstacles)

        if obstacle_count:
            indices = self._rng.choice(len(interior), size=obstacle_count, replace=False)
            self.obstacles = {interior[int(index)] for index in np.atleast_1d(indices)}
        else:
            self.obstacles = set()

        self.obstacles.update((x, 0) for x in range(self.grid_w))
        self.obstacles.update((x, self.grid_h - 1) for x in range(self.grid_w))
        self.obstacles.update((0, y) for y in range(self.grid_h))
        self.obstacles.update((self.grid_w - 1, y) for y in range(self.grid_h))

        viable_starts: list[Position] = []
        for cell in interior:
            if cell in self.obstacles:
                continue
            reachable, _ = self._get_reachable(cell)
            if len(reachable) > 1:
                viable_starts.append(cell)
        if not viable_starts:
            raise RuntimeError("random obstacle placement leaves no viable agent start")

        self.agent_pos = np.asarray(viable_starts[int(self._rng.integers(len(viable_starts)))], dtype=int)
        self._place_random_food()

    def _get_obs(self) -> Observation:
        """Return the odor-direction observation for the current state."""
        best_direction = self._strongest_adjacent_odor_direction()
        if best_direction is None:
            size = 1 if self.odor_simple else 2
            return np.zeros(size, dtype=np.float32)

        dx, dy = best_direction
        absolute_angle = float(np.arctan2(dx, -dy))

        dx, dy = self._HEADING_DIRECTIONS[self.agent_dir]
        heading_angle = float(np.arctan2(dx, -dy))
        relative_angle = (absolute_angle - heading_angle + np.pi) % (2 * np.pi) - np.pi
        sine = float(np.sin(relative_angle))
        cosine = float(np.cos(relative_angle))
        sine = np.round(sine, decimals=2)
        cosine = np.round(cosine, decimals=2)

        if not self.odor_simple:
            observation = np.array(
                [sine, cosine],
                dtype=np.float32,
            )
            return observation

        if np.isclose(sine, 0.0, atol=1e-6):
            value = 0.0 if cosine > 0.0 else 1.0
        else:
            value = -1.0 if sine < 0.0 else 1.0
        return np.array([value], dtype=np.float32)

    def _strongest_adjacent_odor_direction(self) -> Position | None:
        """Return the direction vector to the strongest adjacent free cell."""
        agent = self._as_position(self.agent_pos)
        candidates: list[tuple[float, Position]] = []
        for direction in self._CARDINAL_DIRECTIONS:
            neighbor = (agent[0] + direction[0], agent[1] + direction[1])
            if not self._is_blocked(neighbor):
                candidates.append((self._odor_at(neighbor), direction))
        return max(candidates, default=(0.0, None), key=lambda item: item[0])[1]

    def print_obs(self, reward: float = 0.0, total_reward: float = 0.0) -> None:
        """Print the current observation and reward values."""
        print(f"obs: {self._get_obs()} | step_reward: {reward:.2f} " f"total_reward: {total_reward:.2f}")

    def _apply_layout(self, layout: Sequence[str], *, allow_resize: bool = False) -> None:
        """Parse and apply an ASCII layout.

        Args:
            layout: Nonempty sequence of equal-length strings. ``#`` is an
                obstacle, ``A`` is the agent, and ``F`` is food.
            allow_resize: Resize the grid to the layout dimensions when true.

        Raises:
            ValueError: If the layout is malformed, has duplicate entities, or is
                too small.
        """
        rows = tuple(layout)
        if not rows or not all(isinstance(row, str) for row in rows):
            raise ValueError("layout must be a nonempty sequence of strings")
        width = len(rows[0])
        if width == 0 or any(len(row) != width for row in rows):
            raise ValueError("all layout rows must have equal nonzero length")
        height = len(rows)
        if width < 2 or height < 2:
            raise ValueError("layout must be at least 2x2")
        if not allow_resize and (width, height) != (self.grid_w, self.grid_h):
            raise ValueError("layout dimensions do not match grid_size")

        agents: list[Position] = []
        foods: list[Position] = []
        obstacles: set[Position] = set()
        for y, row in enumerate(rows):
            for x, character in enumerate(row):
                if character == "#":
                    obstacles.add((x, y))
                elif character == "A":
                    agents.append((x, y))
                elif character == "F":
                    foods.append((x, y))

        if len(agents) > 1 or len(foods) > 1:
            raise ValueError("layout may contain at most one agent and one food")

        if allow_resize:
            self.grid_w, self.grid_h = width, height
        self.obstacles = obstacles
        self.agent_pos = np.asarray(agents[0] if agents else (-1, -1), dtype=int)
        self.food_pos = np.asarray(foods[0] if foods else (-1, -1), dtype=int)
        self._odor_map = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)

    def _in_bounds(self, position: Position) -> bool:
        """Return whether ``position`` lies inside the grid."""
        x, y = position
        return 0 <= x < self.grid_w and 0 <= y < self.grid_h

    def _is_blocked(self, position: Position) -> bool:
        """Return whether ``position`` is outside the grid or an obstacle."""
        return not self._in_bounds(position) or position in self.obstacles

    def _odor_at(self, position: Position) -> float:
        """Return odor at a cell, treating blocked cells as obstacle odor."""
        if self._is_blocked(position):
            return self._OBSTACLE_ODOR
        return float(self._odor_map[position[1], position[0]])

    @staticmethod
    def _as_position(position: NDArray[np.integer[Any]]) -> Position:
        """Convert a two-element integer array to a coordinate tuple."""
        return int(position[0]), int(position[1])

    @staticmethod
    def _offset(position: NDArray[np.integer[Any]], direction: Position) -> Position:
        """Offset an array position by a direction vector."""
        return int(position[0]) + direction[0], int(position[1]) + direction[1]

    def render(self) -> NDArray[np.uint8] | None:
        """Render the current state according to :attr:`render_mode`."""
        if self.render_mode == "rgb_array":
            return self._rgb_frame()
        if self.render_mode != "human":
            return None

        grid = [["."] * self.grid_w for _ in range(self.grid_h)]
        for x, y in self.obstacles:
            if self._in_bounds((x, y)):
                grid[y][x] = "#"
        if self._in_bounds(self._as_position(self.agent_pos)):
            x, y = self._as_position(self.agent_pos)
            grid[y][x] = "A"
        if self._in_bounds(self._as_position(self.food_pos)):
            x, y = self._as_position(self.food_pos)
            grid[y][x] = "F"

        print("\n" + "-" * (self.grid_w * 2 - 1))
        for row in grid:
            print(" ".join(row))
        return None

    def _rgb_frame(self) -> NDArray[np.uint8]:
        """Generate an RGB array of shape ``(height, width, 3)``."""
        cell = self.visual_cell_size
        frame = np.zeros((self.grid_h * cell, self.grid_w * cell, 3), dtype=np.uint8)
        grey = np.array([128, 128, 128], dtype=np.uint8)
        green = np.array([0, 255, 0], dtype=np.uint8)
        blue = np.array([0, 0, 255], dtype=np.uint8)
        white = np.array([255, 255, 255], dtype=np.uint8)

        if self.render_odor:
            odor = np.clip(self._odor_map, 0.0, 1.0)
            odor_rgb = np.zeros((self.grid_h, self.grid_w, 3), dtype=np.uint8)
            odor_rgb[..., 1] = np.rint(255.0 * odor).astype(np.uint8)
            frame = np.repeat(np.repeat(odor_rgb, cell, axis=0), cell, axis=1)

        for x, y in self.obstacles:
            if self._in_bounds((x, y)):
                self._fill_cell(frame, (x, y), grey)
        if self._in_bounds(self._as_position(self.food_pos)):
            self._fill_cell(frame, self._as_position(self.food_pos), green)
        if self._in_bounds(self._as_position(self.agent_pos)):
            self._fill_cell(frame, self._as_position(self.agent_pos), blue)
            if self.action_mode == "heading":
                self._draw_heading(frame, white)
        return frame

    def _fill_cell(
        self,
        frame: NDArray[np.uint8],
        position: Position,
        color: NDArray[np.uint8],
    ) -> None:
        """Fill one rendered grid cell with ``color``."""
        x, y = position
        cell = self.visual_cell_size
        frame[y * cell : (y + 1) * cell, x * cell : (x + 1) * cell] = color

    def _draw_heading(self, frame: NDArray[np.uint8], color: NDArray[np.uint8]) -> None:
        """Draw a line indicating the current heading in the agent cell."""
        x, y = self._as_position(self.agent_pos)
        dx, dy = self._HEADING_DIRECTIONS[self.agent_dir]
        cell = self.visual_cell_size
        center_x = x * cell + cell // 2
        center_y = y * cell + cell // 2
        radius = max(1, cell // 2 - max(1, cell // 8))
        tip_x = center_x + dx * radius
        tip_y = center_y + dy * radius
        thickness = max(1, cell // 10)
        steps = max(1, max(abs(tip_x - center_x), abs(tip_y - center_y)))

        xs = np.linspace(center_x, tip_x, steps + 1).astype(int)
        ys = np.linspace(center_y, tip_y, steps + 1).astype(int)
        half = thickness // 2
        height, width = frame.shape[:2]
        for pixel_x, pixel_y in zip(xs, ys, strict=True):
            frame[
                max(0, pixel_y - half) : min(height, pixel_y + half + 1),
                max(0, pixel_x - half) : min(width, pixel_x + half + 1),
            ] = color

    def close(self) -> None:
        """Release rendering resources; this renderer owns none."""
