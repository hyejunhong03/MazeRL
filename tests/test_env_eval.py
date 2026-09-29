import importlib.util
import os
import random
import subprocess

import numpy as np
import pytest

from mazerl.env import MazeEnv, bfs_distances
from mazerl.evaluation import (OraclePolicy, RandomPolicy, evaluate,
                               load_test_set, make_test_set, save_test_set)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGACY_COMMIT = '7a7264e'  # last commit with MazeEnv defined inside maze_rl_project.py


def _legacy_env_class():
    """MazeEnv as it was before the refactor (commit LEGACY_COMMIT)."""
    src = subprocess.run(['git', 'show', f'{LEGACY_COMMIT}:maze_rl_project.py'], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    start = src.index('class MazeEnv:')
    end = src.index('# ═', start)
    ns = {'np': np, 'random': random}
    exec(src[start:end], ns)
    return ns['MazeEnv']


@pytest.mark.parametrize('size', [5, 7, 11])
def test_default_env_matches_legacy(size):
    Legacy = _legacy_env_class()
    random.seed(7)
    old = Legacy(size=size)
    old_mazes = [(old.reset(), old.goal_pos[:]) for _ in range(20)]
    random.seed(7)
    new = MazeEnv(size=size)
    new_mazes = [(new.reset(), new.goal_pos[:]) for _ in range(20)]
    for (o_obs, o_goal), (n_obs, n_goal) in zip(old_mazes, new_mazes):
        assert np.array_equal(o_obs, n_obs) and o_goal == n_goal


def test_loops_keep_maze_connected_and_add_cycles():
    rng = random.Random(0)
    env = MazeEnv(size=11, loop_prob=0.2, rng=rng)
    extra_edges = 0
    for _ in range(50):
        env.reset()
        dist = bfs_distances(env.maze, env.start_pos)
        cells = [(r, c) for r in range(1, 11, 2) for c in range(1, 11, 2)]
        assert all(dist[r, c] >= 0 for r, c in cells)
        # A perfect maze on 25 cells has exactly 24 openings between cells.
        openings = int((env.maze[1:-1, 1:-1] == MazeEnv.PATH).sum()) - len(cells)
        extra_edges += openings - (len(cells) - 1)
    assert extra_edges > 0


def test_test_set_is_reproducible_and_roundtrips(tmp_path):
    a = make_test_set(sizes=(5, 9), n_per_size=10, seed=3, loop_prob=0.1)
    b = make_test_set(sizes=(5, 9), n_per_size=10, seed=3, loop_prob=0.1)
    path = tmp_path / 'ts.npz'
    save_test_set(a, path)
    c = load_test_set(path)
    for size in (5, 9):
        for ea, eb, ec in zip(a[size], b[size], c[size]):
            assert np.array_equal(ea[0], eb[0]) and np.array_equal(ea[0], ec[0])
            assert ea[1:] == eb[1:] == ec[1:]


def test_oracle_is_optimal_and_random_is_not():
    ts = make_test_set(sizes=(7, 11), n_per_size=30, seed=1, loop_prob=0.1,
                       random_start=True)
    oracle = evaluate(OraclePolicy(), ts)
    for size in (7, 11):
        assert oracle[size]['success'] == 1.0
        assert oracle[size]['spl'] == pytest.approx(1.0)
        assert oracle[size]['collisions'] == 0
    rand = evaluate(RandomPolicy(seed=0), ts)
    assert rand[11]['spl'] < 0.2
