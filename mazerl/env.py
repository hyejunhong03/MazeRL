"""
Procedural maze environment shared by every experiment in this repo.

Default arguments reproduce the original MazeEnv exactly (perfect DFS maze,
start at (1,1), goal at the BFS-furthest cell, global `random` module as RNG),
so the legacy scripts behave the same after importing from here.
"""

import random
from collections import deque

import numpy as np


class MazeEnv:
    """
    Grid-based maze environment with procedural generation.

    Maze is generated using recursive backtracking (randomized DFS).
    Observation: flattened grid with walls(1), paths(0), agent(2), goal(3), / 3.
    Actions: 0=up, 1=down, 2=left, 3=right
    Rewards: +goal_reward at goal, -0.2 wall hit, -0.05 step penalty,
             +0.1 × Manhattan-distance decrease (shaping)

    Extensions (all off by default):
      loop_prob     — after DFS, knock down each removable interior wall with
                      this probability, turning the perfect maze into one with
                      loops (multiple routes → shortest path is non-trivial)
      random_start  — start at a random cell instead of (1,1); goal is still
                      the BFS-furthest cell from the start
      rng           — a `random.Random` instance; None uses the global module
      shaping_coef  — weight of the Manhattan-distance shaping term (0.1 in
                      the original); 0 leaves only goal / wall / step rewards
    """

    WALL = 1
    PATH = 0
    AGENT = 2
    GOAL = 3

    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U, D, L, R
    ACTION_NAMES = ['↑', '↓', '←', '→']

    def __init__(self, size=7, goal_reward=10.0, loop_prob=0.0,
                 random_start=False, rng=None, shaping_coef=0.1):
        assert size % 2 == 1 and size >= 5, "Maze size must be odd and >= 5"
        self.size = size
        self.goal_reward = goal_reward
        self.loop_prob = loop_prob
        self.random_start = random_start
        self.rng = rng if rng is not None else random
        self.shaping_coef = shaping_coef
        self.maze = None
        self.agent_pos = None
        self.goal_pos = None
        self.start_pos = None
        self.max_steps = size * size * 3
        self.steps = 0
        self.action_space_n = 4
        self.obs_dim = size * size

    def _generate_maze(self):
        """Recursive backtracking maze generation."""
        maze = np.ones((self.size, self.size), dtype=np.int32)
        stack = [(1, 1)]
        maze[1, 1] = self.PATH

        directions = [(0, 2), (0, -2), (2, 0), (-2, 0)]

        while stack:
            cy, cx = stack[-1]
            self.rng.shuffle(directions)
            carved = False

            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx
                if (0 < ny < self.size - 1 and 0 < nx < self.size - 1
                        and maze[ny, nx] == self.WALL):
                    maze[cy + dy // 2, cx + dx // 2] = self.PATH
                    maze[ny, nx] = self.PATH
                    stack.append((ny, nx))
                    carved = True
                    break

            if not carved:
                stack.pop()

        if self.loop_prob > 0:
            self._add_loops(maze)

        return maze

    def _add_loops(self, maze):
        """Remove interior walls that sit between two cells (odd, odd)."""
        for r in range(1, self.size - 1):
            for c in range(1, self.size - 1):
                if maze[r, c] != self.WALL:
                    continue
                horizontal = r % 2 == 1 and c % 2 == 0  # joins (r,c-1)-(r,c+1)
                vertical = r % 2 == 0 and c % 2 == 1    # joins (r-1,c)-(r+1,c)
                if (horizontal or vertical) and self.rng.random() < self.loop_prob:
                    maze[r, c] = self.PATH

    def _find_goal(self):
        """BFS to find the cell furthest from start — maximizes difficulty."""
        visited = set()
        queue = deque([(self.start_pos[0], self.start_pos[1], 0)])
        visited.add((self.start_pos[0], self.start_pos[1]))
        furthest = self.start_pos[:]
        max_dist = 0

        while queue:
            r, c, d = queue.popleft()
            if d > max_dist:
                max_dist = d
                furthest = [r, c]
            for dy, dx in self.ACTIONS:
                nr, nc = r + dy, c + dx
                if (0 <= nr < self.size and 0 <= nc < self.size
                        and (nr, nc) not in visited
                        and self.maze[nr, nc] == self.PATH):
                    visited.add((nr, nc))
                    queue.append((nr, nc, d + 1))

        return furthest

    def _pick_start(self):
        if not self.random_start:
            return [1, 1]
        cells = [(r, c) for r in range(1, self.size, 2)
                 for c in range(1, self.size, 2)]
        return list(self.rng.choice(cells))

    def reset(self, maze=None, start=None, goal=None):
        """
        Start a new episode on a freshly generated maze, or — when `maze`,
        `start` and `goal` are given — on that fixed layout (used by the
        evaluation test sets).
        """
        if maze is not None:
            assert maze.shape == (self.size, self.size)
            self.maze = np.asarray(maze, dtype=np.int32).copy()
            self.start_pos = list(start)
            self.goal_pos = list(goal)
        else:
            self.maze = self._generate_maze()
            self.start_pos = self._pick_start()
            self.goal_pos = self._find_goal()
        self.agent_pos = self.start_pos[:]
        self.steps = 0
        return self._get_obs()

    def _get_obs(self):
        obs = self.maze.copy().astype(np.float32)
        obs[self.agent_pos[0], self.agent_pos[1]] = self.AGENT
        obs[self.goal_pos[0], self.goal_pos[1]] = self.GOAL
        return obs.flatten() / 3.0  # normalize to [0, 1]

    def _manhattan(self):
        return abs(self.agent_pos[0] - self.goal_pos[0]) + \
               abs(self.agent_pos[1] - self.goal_pos[1])

    def step(self, action):
        self.steps += 1
        prev_dist = self._manhattan()

        dy, dx = self.ACTIONS[action]
        ny, nx = self.agent_pos[0] + dy, self.agent_pos[1] + dx

        wall_hit = False
        if (0 <= ny < self.size and 0 <= nx < self.size
                and self.maze[ny, nx] != self.WALL):
            self.agent_pos = [ny, nx]
        else:
            wall_hit = True

        # Reward design
        done = False
        if self.agent_pos == self.goal_pos:
            reward = self.goal_reward
            done = True
        elif wall_hit:
            reward = -0.2
        else:
            # Distance-based reward shaping
            new_dist = self._manhattan()
            reward = -0.05 + self.shaping_coef * (prev_dist - new_dist)

        if self.steps >= self.max_steps:
            done = True

        info = {'success': self.agent_pos == self.goal_pos,
                'steps': self.steps, 'wall_hit': wall_hit}
        return self._get_obs(), reward, done, info


def bfs_distances(maze, src):
    """Shortest-path step count from `src` to every cell; -1 for unreachable."""
    size = maze.shape[0]
    dist = np.full(maze.shape, -1, dtype=np.int32)
    dist[src[0], src[1]] = 0
    queue = deque([(src[0], src[1])])
    while queue:
        r, c = queue.popleft()
        for dy, dx in MazeEnv.ACTIONS:
            nr, nc = r + dy, c + dx
            if (0 <= nr < size and 0 <= nc < size and dist[nr, nc] < 0
                    and maze[nr, nc] != MazeEnv.WALL):
                dist[nr, nc] = dist[r, c] + 1
                queue.append((nr, nc))
    return dist
