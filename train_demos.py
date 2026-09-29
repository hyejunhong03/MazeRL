"""
Stage 3: how demonstration quantity and quality affect Behavior Cloning.

    python3 train_demos.py --seed 0 --config n2000
    python3 train_demos.py --seed 0 --config all

Every config trains the same ActorCritic by BC on perfect 5/7/9/11 mazes.
Maze layouts depend only on the seed, so configs with the same demo count see
the same mazes and differ only in how the demonstrator acts / is labelled.
Training runs max(30 epochs, 10k gradient steps).

Writes runs/demo_<config>_seed<S>/{model.pt, meta.json, eval_*.json}.
"""

import argparse
import json
import math
import os
import random

import torch

from evaluate import evaluate_and_save
from mazerl.imitation import Dataset, collect_expert_demos, train_bc
from mazerl.ppo import ActorCritic, set_seed

SIZES = [5, 7, 9, 11]
OBS_DIM = 121
BATCH = 256

# name → (demos per size, demonstrator kwargs)
CONFIGS = {f'n{n}': (n, {}) for n in [250, 500, 1000, 2000, 4000, 8000, 16000]}
CONFIGS.update({
    'noisy_eps0.1': (2000, dict(noise_eps=0.1, label='executed')),
    'noisy_eps0.3': (2000, dict(noise_eps=0.3, label='executed')),
    'dart_eps0.1': (2000, dict(noise_eps=0.1, label='expert')),
    'dart_eps0.3': (2000, dict(noise_eps=0.3, label='expert')),
    'detour': (2000, dict(detour_prob=1.0, label='executed')),
    'detour_expertlabel': (2000, dict(detour_prob=1.0, label='expert')),
})


def run(name, seed, threads):
    n_demos, kw = CONFIGS[name]
    set_seed(seed)
    torch.set_num_threads(threads)
    noise_rng = random.Random(seed * 1000 + 3) if kw else None
    ds = collect_expert_demos(Dataset(OBS_DIM), SIZES, n_demos,
                              random.Random(seed * 1000 + 1),
                              noise_rng=noise_rng, **kw)
    stats = ds.demo_stats
    steps_per_epoch = math.ceil(len(ds) / BATCH)
    epochs = max(30, math.ceil(10_000 / steps_per_epoch))
    model = ActorCritic(OBS_DIM, 4, hidden=256)
    _, losses, accs = train_bc(model, ds, epochs=epochs, batch_size=BATCH)
    print(f"{name} seed {seed}: {stats} epochs={epochs} acc={accs[-1]:.3f}", flush=True)

    out_dir = f'runs/demo_{name}_seed{seed}'
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump({'config': name, 'seed': seed, 'demos_per_size': n_demos,
                   'demonstrator': kw, 'demo_stats': stats, 'epochs': epochs,
                   'train_loss': losses[-1], 'train_acc': accs[-1]}, f, indent=2)
    evaluate_and_save(model, out_dir, f'demo_{name} seed {seed}', obs_dim=OBS_DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--config', default='all', choices=['all', *CONFIGS])
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    for name in (CONFIGS if args.config == 'all' else [args.config]):
        run(name, args.seed, args.threads)


if __name__ == '__main__':
    main()
