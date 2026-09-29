"""
Partial observation: what the agent sees, what it remembers, and two experts.

Observation models (each has reset(env), obs(env) -> float32 vector, and dim):
  FullView       — the original full-maze observation, padded to max_size².
  'fullmap'      — MapMemory with a window covering the whole maze: full
                   information in the map's one-hot plane encoding (control
                   for encoding vs. information).
  LocalView(k)   — k×k window centred on the agent (walls, goal if inside),
                   plus the goal's relative offset; no memory. Cells outside
                   the maze count as walls. Walls do not occlude.
  MapMemory(k)   — everything seen so far through the same k×k window, laid
                   out in a fixed max_size×max_size frame: planes for known
                   free, known wall, visited, agent, goal. Unknown cells are 0
                   in both the free and wall planes. Outside-maze cells are
                   known walls.

Experts:
  privileged — BFS on the full maze (the stage-1 expert). The student cannot
               see what it bases unexplored junction choices on.
  optimistic — BFS on the remembered map with unknown cells assumed free
               (free-space assumption, as in D* Lite). Uses only what the
               MapMemory student has, so it is realisable by that student.
               Always reaches the goal: every failed plan reveals a wall.
"""

import numpy as np
import torch

from .env import MazeEnv, bfs_distances
from .imitation import optimal_action_mask
from .ppo import pad_obs


class FullView:
    def __init__(self, k=None, max_size=11):
        self.dim = max_size * max_size

    def reset(self, env):
        pass

    def obs(self, env):
        return pad_obs(env._get_obs(), self.dim)


class LocalView:
    def __init__(self, k=5, max_size=11):
        assert k % 2 == 1
        self.k, self.r, self.max_size = k, k // 2, max_size
        self.dim = 2 * k * k + 2

    def reset(self, env):
        pass

    def obs(self, env):
        r0, c0 = env.agent_pos
        walls = np.ones((self.k, self.k), dtype=np.float32)
        goal = np.zeros((self.k, self.k), dtype=np.float32)
        for i in range(self.k):
            for j in range(self.k):
                r, c = r0 - self.r + i, c0 - self.r + j
                if 0 <= r < env.size and 0 <= c < env.size:
                    walls[i, j] = env.maze[r, c] == MazeEnv.WALL
                    goal[i, j] = [r, c] == env.goal_pos
        rel = np.array([env.goal_pos[0] - r0, env.goal_pos[1] - c0],
                       dtype=np.float32) / (self.max_size - 1)
        return np.concatenate([walls.ravel(), goal.ravel(), rel])


class MapMemory:
    def __init__(self, k=5, max_size=11):
        assert k % 2 == 1
        self.k, self.r, self.max_size = k, k // 2, max_size
        self.dim = 5 * max_size * max_size

    def reset(self, env):
        n = self.max_size
        self.free = np.zeros((n, n), dtype=np.float32)
        self.wall = np.zeros((n, n), dtype=np.float32)
        self.wall[env.size:, :] = 1  # outside this maze (smaller mazes are
        self.wall[:, env.size:] = 1  # laid out in the top-left corner)
        self.visited = np.zeros((n, n), dtype=np.float32)
        self.update(env)

    def update(self, env):
        r0, c0 = env.agent_pos
        r_lo, r_hi = max(r0 - self.r, 0), min(r0 + self.r + 1, env.size)
        c_lo, c_hi = max(c0 - self.r, 0), min(c0 + self.r + 1, env.size)
        window = env.maze[r_lo:r_hi, c_lo:c_hi]
        self.wall[r_lo:r_hi, c_lo:c_hi] = window == MazeEnv.WALL
        self.free[r_lo:r_hi, c_lo:c_hi] = window != MazeEnv.WALL
        self.visited[r0, c0] = 1

    def obs(self, env):
        self.update(env)
        n = self.max_size
        agent = np.zeros((n, n), dtype=np.float32)
        agent[env.agent_pos[0], env.agent_pos[1]] = 1
        goal = np.zeros((n, n), dtype=np.float32)
        goal[env.goal_pos[0], env.goal_pos[1]] = 1
        return np.concatenate([self.free.ravel(), self.wall.ravel(),
                               self.visited.ravel(), agent.ravel(), goal.ravel()])

    def optimistic_maze(self, env):
        """Maze as the agent believes it: known walls are walls, rest is free."""
        return self.wall[:env.size, :env.size].astype(np.int32)


class Expert:
    """Labels a state with the privileged or optimistic optimal-action set."""

    def __init__(self, kind, k=5, max_size=11):
        assert kind in ('privileged', 'optimistic')
        self.kind = kind
        self.memory = MapMemory(k, max_size) if kind == 'optimistic' else None

    def reset(self, env):
        if self.kind == 'privileged':
            self.dist = bfs_distances(env.maze, env.goal_pos)
        else:
            self.memory.reset(env)

    def mask(self, env):
        if self.kind == 'privileged':
            return optimal_action_mask(self.dist, env.agent_pos)
        self.memory.update(env)
        dist = bfs_distances(self.memory.optimistic_maze(env), env.goal_pos)
        return optimal_action_mask(dist, env.agent_pos)


class PartialPolicy:
    """Evaluation wrapper: builds its own observation instead of env's."""

    def __init__(self, model, obs_model, sample=False, seed=0):
        self.model = model.eval()
        self.obs_model = obs_model
        self.sample = sample
        self.gen = torch.Generator().manual_seed(seed)

    def reset(self, env):
        self.obs_model.reset(env)

    @torch.no_grad()
    def act(self, obs, env):
        x = torch.as_tensor(self.obs_model.obs(env)).unsqueeze(0)
        logits = self.model(x)[0]
        if self.sample:
            probs = torch.softmax(logits, -1)
            return int(torch.multinomial(probs, 1, generator=self.gen).item())
        return int(logits.argmax(-1).item())


class ExpertPolicy:
    """Runs an Expert directly (for measuring the teacher's own ceiling)."""

    def __init__(self, kind, k=5):
        self.expert = Expert(kind, k)

    def reset(self, env):
        self.expert.reset(env)

    def act(self, obs, env):
        return int(np.argmax(self.expert.mask(env)))


def make_obs_model(kind, k=5):
    if kind == 'fullmap':
        return MapMemory(k=21)
    return {'full': FullView, 'local': LocalView, 'map': MapMemory}[kind](k)


def collect_partial_demos(dataset, obs_model, expert, sizes, n_per_size, rng,
                          random_start=True):
    """Expert-driven rollouts; record (student observation, expert mask)."""
    n_steps = 0
    for size in sizes:
        env = MazeEnv(size=size, rng=rng, random_start=random_start)
        for _ in range(n_per_size):
            env.reset()
            obs_model.reset(env)
            expert.reset(env)
            done = False
            while not done:
                mask = expert.mask(env)
                dataset.add(obs_model.obs(env), mask)
                _, _, done, _ = env.step(int(np.argmax(mask)))
                n_steps += 1
    return n_steps


@torch.no_grad()
def collect_partial_dagger(dataset, model, obs_model, expert, sizes,
                           n_per_size, rng, beta, max_visits=3,
                           random_start=True):
    """β-mixture rollouts of expert and greedy student, labelled by expert.

    Unlike the full-observation version, the student's observation depends on
    its history (memory), so states are keyed by (position, observation) and
    an episode ends once a position is visited `max_visits` times.
    """
    successes = []
    for size in sizes:
        env = MazeEnv(size=size, rng=rng, random_start=random_start)
        for _ in range(n_per_size):
            env.reset()
            obs_model.reset(env)
            expert.reset(env)
            visits = {}
            done = False
            info = {'success': False}
            while not done:
                key = tuple(env.agent_pos)
                visits[key] = visits.get(key, 0) + 1
                if visits[key] > max_visits:
                    break
                mask = expert.mask(env)
                obs = obs_model.obs(env)
                dataset.add(obs, mask)
                if rng.random() < beta:
                    action = int(np.argmax(mask))
                else:
                    action = int(model(torch.as_tensor(obs).unsqueeze(0))[0]
                                 .argmax(-1).item())
                _, _, done, info = env.step(action)
            successes.append(info['success'])
    return float(np.mean(successes))
