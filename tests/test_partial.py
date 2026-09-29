import random

import numpy as np

from mazerl.env import MazeEnv
from mazerl.evaluation import evaluate, make_test_set
from mazerl.partial import Expert, ExpertPolicy, LocalView, MapMemory


def test_map_memory_only_knows_cells_inside_past_windows():
    env = MazeEnv(size=11, rng=random.Random(0), random_start=True)
    env.reset()
    mem = MapMemory(k=5)
    mem.reset(env)
    seen = np.zeros((11, 11), dtype=bool)
    rng = random.Random(1)
    for _ in range(30):
        r, c = env.agent_pos
        seen[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] = True
        o = mem.obs(env).reshape(5, 11, 11)
        known = (o[0] + o[1]) > 0
        assert np.array_equal(known, seen)
        assert np.array_equal(o[1][seen], (env.maze == MazeEnv.WALL)[seen])
        env.step(rng.randrange(4))


def test_local_view_marks_outside_as_wall_and_sees_goal():
    env = MazeEnv(size=7, rng=random.Random(0))
    env.reset()
    v = LocalView(k=5).obs(env)
    walls = v[:25].reshape(5, 5)
    assert walls[0].all() and walls[:, 0].all()  # agent at (1,1): row/col -1 outside
    assert v.shape == (LocalView(k=5).dim,)


def test_optimistic_expert_always_reaches_goal_with_random_start():
    ts = make_test_set(sizes=(9, 11), n_per_size=30, seed=2, random_start=True)
    r = evaluate(ExpertPolicy('optimistic'), ts)
    assert r[9]['success'] == r[11]['success'] == 1.0
    assert r[11]['spl'] < 0.99  # it has to explore sometimes


def test_optimistic_expert_is_optimal_from_the_fixed_corner_start():
    ts = make_test_set(sizes=(11,), n_per_size=50, seed=3)
    assert evaluate(ExpertPolicy('optimistic'), ts)[11]['spl'] == 1.0
