# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RL Maze Explorer — agents learn to solve procedurally generated mazes with curriculum learning (5x5 → 7x7 → 9x9 → 11x11). Python + PyTorch (CPU). Being extended toward imitation learning (BFS/A* expert → BC → DAgger → BC+PPO), then partial observation.

## Layout

- `mazerl/env.py` — `MazeEnv` (shared by every script) and `bfs_distances`. Default args reproduce the original env bit-for-bit; `loop_prob`, `random_start`, `rng` are opt-in extensions. `reset(maze=, start=, goal=)` replays a fixed layout.
- `mazerl/ppo.py` — `ActorCritic`, `RolloutBuffer`, `PPOTrainer`, `pad_obs`, `train_curriculum(seed=..., on_level_end=...)` (PPO v3 config).
- `mazerl/imitation.py` — BFS expert labels as optimal-action masks, `collect_expert_demos`, `train_bc` (set-valued CE, actor only), `collect_dagger_states` (β-mixture, ends episode on 3rd revisit).
- `mazerl/evaluation.py` — fixed test sets (`make/save/load_test_set`), policy wrappers (`ModelPolicy` greedy, `OraclePolicy` BFS, `RandomPolicy`), `evaluate()` metrics, `aggregate()` across seeds.
- `train_ppo.py --seed N` — one PPO run → `runs/ppo_seedN/{model.pt,history.json,eval_*.json}`.
- `train_imitation.py --seed N` — BC-1000/2000/4000 + DAgger at BC-4000's label budget → `runs/{bc*,dagger}_seedN/` (+ `curve.json`).
- `evaluate.py` — evaluate a checkpoint / oracle / random on `data/test_<name>.npz` (generated on first use from `TEST_SETS`).
- `summarize.py runs/*/eval_perfect.json` — mean ± std table across seeds.
- `maze_rl_project.py` — original PPO v3 experiment + composite visualization (now imports from `mazerl`).
- `maze_dqn_project.py`, `maze_ppo_lstm_project.py` — archived comparison experiments; they import the shared `MazeEnv` but keep their own agents.

## Running

```bash
python3 train_ppo.py --seed 0                       # ~13 min single-process
python3 evaluate.py --policy ppo --ckpt runs/ppo_seed0/model.pt --test-set loops10
python3 summarize.py runs/ppo_seed*/eval_perfect.json
python3 -m pytest -q -p no:anyio tests              # anyio plugin is broken on this machine
```

## Evaluation conventions

- Report numbers from `evaluate()` on the fixed test sets, never from training-time success (that is stochastic, last-50-episodes, on a moving maze stream).
- Evaluation is greedy (argmax). A deterministic policy that bumps a wall sees the same observation again and repeats forever — that failure mode is real and shows up as collisions ≈ steps.
- Always run multiple seeds and report mean ± std.
- SPL uses actions taken (wall bumps included) as path length.
- In perfect mazes (`loop_prob=0`) the path between two cells is unique, so "shortest path" is trivial; use `loops10` when optimality matters.

## Key Design Details

- Observations are zero-padded to `max_size^2` so one network handles all curriculum levels (and cannot take mazes larger than 11×11)
- Maze sizes must be odd and >= 5
- `max_steps = size * size * 3`
- Reward: +(10 + size) at goal in curriculum training, -0.2 wall hit, -0.05 step, +0.1 × Manhattan-distance decrease
