"""
environment.py
Custom OpenAI Gym grid-world environment for autonomous navigation.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class NavGridEnv(gym.Env):
    """
    A 2D grid-world where an agent navigates from a start cell to a goal
    while avoiding randomly placed obstacles.

    Observation: flat array of [agent_row, agent_col, goal_row, goal_col,
                                 obstacle_map (map_size * map_size booleans)]
    Actions:     Discrete(4) — 0=up, 1=down, 2=left, 3=right
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

    def __init__(self, map_size: int = 20, num_obstacles: int = 8, max_steps: int = 200):
        super().__init__()
        self.map_size = map_size
        self.num_obstacles = num_obstacles
        self.max_steps = max_steps

        obs_dim = 4 + map_size * map_size
        self.observation_space = spaces.Box(
            low=0.0, high=float(map_size), shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        self._grid = None
        self._agent_pos = None
        self._goal_pos = None
        self._steps = 0

    # ------------------------------------------------------------------
    # Core Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        self._grid = np.zeros((self.map_size, self.map_size), dtype=np.float32)
        self._place_obstacles()
        self._agent_pos = self._random_free_cell()
        self._goal_pos = self._random_free_cell(exclude=self._agent_pos)
        return self._get_obs(), {}

    def step(self, action: int):
        dr, dc = self.ACTIONS[action]
        new_r = self._agent_pos[0] + dr
        new_c = self._agent_pos[1] + dc

        prev_dist = self._dist_to_goal(self._agent_pos)

        # Collision: wall or obstacle
        if not self._in_bounds(new_r, new_c) or self._grid[new_r, new_c] == 1:
            reward = -50.0
            terminated = True
            return self._get_obs(), reward, terminated, False, {"outcome": "collision"}

        self._agent_pos = (new_r, new_c)
        self._steps += 1
        new_dist = self._dist_to_goal(self._agent_pos)

        # Reached goal
        if self._agent_pos == self._goal_pos:
            reward = 100.0
            return self._get_obs(), reward, True, False, {"outcome": "success"}

        # Step reward: progress + small penalty
        reward = 0.5 * (prev_dist - new_dist) - 0.1

        truncated = self._steps >= self.max_steps
        return self._get_obs(), reward, False, truncated, {}

    def render(self):
        """Print a simple ASCII render of the current state."""
        grid = [["." for _ in range(self.map_size)] for _ in range(self.map_size)]
        for r in range(self.map_size):
            for c in range(self.map_size):
                if self._grid[r, c] == 1:
                    grid[r][c] = "#"
        gr, gc = self._goal_pos
        grid[gr][gc] = "G"
        ar, ac = self._agent_pos
        grid[ar][ac] = "A"
        print("\n".join(" ".join(row) for row in grid))
        print()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _place_obstacles(self):
        placed = 0
        while placed < self.num_obstacles:
            r = self.np_random.integers(0, self.map_size)
            c = self.np_random.integers(0, self.map_size)
            if self._grid[r, c] == 0:
                self._grid[r, c] = 1
                placed += 1

    def _random_free_cell(self, exclude=None):
        while True:
            r = int(self.np_random.integers(0, self.map_size))
            c = int(self.np_random.integers(0, self.map_size))
            if self._grid[r, c] == 0 and (r, c) != exclude:
                return (r, c)

    def _in_bounds(self, r, c):
        return 0 <= r < self.map_size and 0 <= c < self.map_size

    def _dist_to_goal(self, pos):
        return abs(pos[0] - self._goal_pos[0]) + abs(pos[1] - self._goal_pos[1])

    def _get_obs(self):
        ar, ac = self._agent_pos
        gr, gc = self._goal_pos
        return np.concatenate([
            np.array([ar, ac, gr, gc], dtype=np.float32),
            self._grid.flatten(),
        ])
