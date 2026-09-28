"""
Evaluation harness: fixed test-maze sets, policy wrappers and metrics.

Training generates a fresh maze every episode, so "last-50-episode success
during training" mixes exploration noise with a moving target. Everything here
evaluates a frozen, greedy policy on the same saved mazes, so numbers are
comparable across algorithms and seeds.

Metrics (per maze size):
  success   — fraction of episodes that reach the goal within max_steps
  spl       — Success weighted by Path Length (Anderson et al., 2018):
              mean over episodes of  S_i * L_i / max(P_i, L_i)
              L_i = BFS shortest-path length, P_i = actions taken
              (wall bumps count as actions, so they lower SPL)
  collisions— mean wall hits per episode
  steps     — mean actions per episode (failures count as max_steps)
  path_ratio— mean P_i / L_i over successful episodes only
"""

import json
import random

import numpy as np
import torch

from .env import MazeEnv, bfs_distances
from .ppo import ActorCritic, pad_obs


# ── Test sets ────────────────────────────────────────────────────

def make_test_set(sizes=(5, 7, 9, 11), n_per_size=200, seed=12345,
                  loop_prob=0.0, random_start=False):
    """Generate a reproducible set of (maze, start, goal) per size.

    Uses its own RNG, so it does not depend on (or disturb) training seeds.
    """
    rng = random.Random(seed)
    test_set = {'meta': {'sizes': list(sizes), 'n_per_size': n_per_size,
                         'seed': seed, 'loop_prob': loop_prob,
                         'random_start': random_start}}
    for size in sizes:
        env = MazeEnv(size=size, loop_prob=loop_prob,
                      random_start=random_start, rng=rng)
        episodes = []
        for _ in range(n_per_size):
            env.reset()
            shortest = int(bfs_distances(env.maze, env.start_pos)[
                env.goal_pos[0], env.goal_pos[1]])
            episodes.append((env.maze.copy(), tuple(env.start_pos),
                             tuple(env.goal_pos), shortest))
        test_set[size] = episodes
    return test_set


def save_test_set(test_set, path):
    arrays = {'meta': np.array(json.dumps(test_set['meta']))}
    for size in test_set['meta']['sizes']:
        eps = test_set[size]
        arrays[f'maze_{size}'] = np.stack([e[0] for e in eps]).astype(np.int8)
        arrays[f'start_{size}'] = np.array([e[1] for e in eps], dtype=np.int32)
        arrays[f'goal_{size}'] = np.array([e[2] for e in eps], dtype=np.int32)
        arrays[f'shortest_{size}'] = np.array([e[3] for e in eps], dtype=np.int32)
    np.savez_compressed(path, **arrays)


def load_test_set(path):
    data = np.load(path)
    meta = json.loads(str(data['meta']))
    test_set = {'meta': meta}
    for size in meta['sizes']:
        test_set[size] = [
            (m.astype(np.int32), tuple(s), tuple(g), int(l))
            for m, s, g, l in zip(data[f'maze_{size}'], data[f'start_{size}'],
                                  data[f'goal_{size}'], data[f'shortest_{size}'])
        ]
    return test_set


# ── Policies ─────────────────────────────────────────────────────
# A policy exposes reset(env) at episode start and act(obs, env) -> int.
# `env` is passed so privileged policies (the BFS oracle) can read the maze.

class ModelPolicy:
    """Action from an ActorCritic-style model: greedy (argmax) by default,
    or sampled from the softmax with its own seeded generator."""

    def __init__(self, model, obs_dim, sample=False, seed=0):
        self.model = model.eval()
        self.obs_dim = obs_dim
        self.sample = sample
        self.gen = torch.Generator().manual_seed(seed)

    def reset(self, env):
        pass

    @torch.no_grad()
    def act(self, obs, env):
        x = torch.as_tensor(pad_obs(obs, self.obs_dim)).unsqueeze(0)
        logits = self.model(x)[0]
        if self.sample:
            probs = torch.softmax(logits, -1)
            return int(torch.multinomial(probs, 1, generator=self.gen).item())
        return int(logits.argmax(-1).item())


class OraclePolicy:
    """Moves to a neighbour with smaller BFS distance to the goal."""

    def reset(self, env):
        self.dist = bfs_distances(env.maze, env.goal_pos)

    def act(self, obs, env):
        r, c = env.agent_pos
        best, best_a = None, 0
        for a, (dy, dx) in enumerate(MazeEnv.ACTIONS):
            d = self.dist[r + dy, c + dx]
            if d >= 0 and (best is None or d < best):
                best, best_a = d, a
        return best_a


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def reset(self, env):
        pass

    def act(self, obs, env):
        return self.rng.randrange(4)


def load_ppo_policy(ckpt_path, obs_dim=121, hidden=256, sample=False):
    model = ActorCritic(obs_dim, 4, hidden=hidden)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    return ModelPolicy(model, obs_dim, sample=sample)


# ── Evaluation ───────────────────────────────────────────────────

def run_episode(policy, size, maze, start, goal):
    env = MazeEnv(size=size)
    obs = env.reset(maze=maze, start=start, goal=goal)
    policy.reset(env)
    collisions = 0
    path = [tuple(env.agent_pos)]
    done = False
    while not done:
        obs, _, done, info = env.step(policy.act(obs, env))
        collisions += info['wall_hit']
        path.append(tuple(env.agent_pos))
    return {'success': bool(info['success']), 'steps': info['steps'],
            'collisions': collisions, 'path': path}


def evaluate(policy, test_set):
    """Run `policy` on every test maze; returns per-size metrics + raw arrays."""
    results = {}
    for size in test_set['meta']['sizes']:
        succ, steps, coll, spl, ratio = [], [], [], [], []
        for maze, start, goal, shortest in test_set[size]:
            ep = run_episode(policy, size, maze, start, goal)
            succ.append(ep['success'])
            steps.append(ep['steps'])
            coll.append(ep['collisions'])
            spl.append(ep['success'] * shortest / max(ep['steps'], shortest))
            if ep['success']:
                ratio.append(ep['steps'] / shortest)
        results[size] = {
            'success': float(np.mean(succ)),
            'spl': float(np.mean(spl)),
            'collisions': float(np.mean(coll)),
            'steps': float(np.mean(steps)),
            'path_ratio': float(np.mean(ratio)) if ratio else float('nan'),
            'n': len(succ),
        }
    return results


METRICS = ['success', 'spl', 'collisions', 'steps', 'path_ratio']


def aggregate(runs):
    """Mean and std across runs (e.g. seeds) of evaluate() outputs."""
    sizes = [s for s in runs[0] if s != 'meta']
    out = {}
    for size in sizes:
        out[size] = {}
        for m in METRICS:
            vals = np.array([r[size][m] for r in runs], dtype=np.float64)
            vals = vals[~np.isnan(vals)]  # path_ratio is NaN when nothing succeeded
            out[size][m] = {'mean': float(vals.mean()) if len(vals) else float('nan'),
                            'std': float(vals.std()) if len(vals) else float('nan'),
                            'n_runs': len(runs)}
    return out


def format_table(results, title=''):
    """Pretty-print evaluate() or aggregate() output."""
    def cell(v, pct=False):
        if isinstance(v, dict):
            mean, std = v['mean'], v['std']
            if pct:
                return f"{mean*100:5.1f}±{std*100:4.1f}"
            return f"{mean:6.2f}±{std:5.2f}"
        return f"{v*100:5.1f}" if pct else f"{v:6.2f}"

    lines = [title] if title else []
    lines.append(f"{'size':>5} │ {'success%':>11} │ {'SPL%':>11} │ "
                 f"{'collisions':>13} │ {'steps':>13} │ {'path_ratio':>13}")
    for size, r in results.items():
        if size == 'meta':
            continue
        lines.append(f"{size:>2}×{size:<2} │ {cell(r['success'], True):>11} │ "
                     f"{cell(r['spl'], True):>11} │ {cell(r['collisions']):>13} │ "
                     f"{cell(r['steps']):>13} │ {cell(r['path_ratio']):>13}")
    return "\n".join(lines)
