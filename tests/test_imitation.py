import random

import numpy as np
import torch
import torch.nn.functional as F

from mazerl.env import MazeEnv, bfs_distances
from mazerl.imitation import (Dataset, bc_loss, collect_dagger_states,
                              collect_expert_demos, optimal_action_mask)
from mazerl.ppo import ActorCritic


def test_mask_marks_exactly_the_shortest_moves():
    env = MazeEnv(size=11, loop_prob=0.3, rng=random.Random(0))
    for _ in range(20):
        env.reset()
        dist = bfs_distances(env.maze, env.goal_pos)
        for r in range(1, 10):
            for c in range(1, 10):
                if env.maze[r, c] == MazeEnv.WALL or (r, c) == tuple(env.goal_pos):
                    continue
                mask = optimal_action_mask(dist, (r, c))
                assert mask.any()
                for a, (dy, dx) in enumerate(MazeEnv.ACTIONS):
                    nd = dist[r + dy, c + dx]
                    assert mask[a] == (nd >= 0 and nd == dist[r, c] - 1)


def test_expert_demos_follow_shortest_path():
    ds = collect_expert_demos(Dataset(121), [9], 10, random.Random(0))
    env = MazeEnv(size=9, rng=random.Random(0))
    total = 0
    for _ in range(10):
        env.reset()
        total += bfs_distances(env.maze, env.start_pos)[tuple(env.goal_pos)]
    assert len(ds) == total


def test_bc_loss_is_cross_entropy_for_single_label():
    logits = torch.randn(8, 4)
    target = torch.randint(0, 4, (8,))
    mask = F.one_hot(target, 4).bool()
    assert torch.allclose(bc_loss(logits, mask), F.cross_entropy(logits, target))


def test_dagger_with_beta_one_is_the_expert():
    ds = Dataset(121)
    succ = collect_dagger_states(ds, ActorCritic(121, 4, hidden=32), [7, 11], 5,
                                 random.Random(0), beta=1.0)
    assert succ == 1.0


def test_imperfect_demos_share_mazes_and_label_correctly():
    clean = collect_expert_demos(Dataset(121), [9], 20, random.Random(4))
    noisy = collect_expert_demos(Dataset(121), [9], 20, random.Random(4),
                                 noise_eps=0.3, label='executed',
                                 noise_rng=random.Random(1))
    dart = collect_expert_demos(Dataset(121), [9], 20, random.Random(4),
                                noise_eps=0.3, noise_rng=random.Random(1))
    # same mazes → identical first observation; same noise stream → same states
    assert np.array_equal(clean.obs[0], noisy.obs[0])
    assert len(noisy) == len(dart) > len(clean)
    assert all(np.array_equal(a, b) for a, b in zip(noisy.obs, dart.obs))
    assert all(m.sum() == 1 for m in noisy.mask)
    assert noisy.demo_stats['nonoptimal_label_frac'] > 0.1
    assert dart.demo_stats['nonoptimal_label_frac'] == 0


def test_detours_leave_the_path_and_come_back():
    d = collect_expert_demos(Dataset(121), [11], 30, random.Random(0),
                             detour_prob=1.0, label='executed',
                             noise_rng=random.Random(0))
    assert 1.05 < d.demo_stats['mean_len_ratio'] < 2.0
    assert 0 < d.demo_stats['nonoptimal_label_frac'] < 0.3
