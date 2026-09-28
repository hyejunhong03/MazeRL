"""
Train PPO (v3 configuration) for one seed, then evaluate on the fixed test sets.

    python3 train_ppo.py --seed 0
    python3 train_ppo.py --seed 1 --loop-prob 0.1 --out-dir runs/ppo_loops_seed1

Outputs in --out-dir: model.pt, history.json (training curves),
eval_<test_set>.json (greedy) and eval_<test_set>_sampled.json per test set.
"""

import argparse
import json
import os

import torch

from evaluate import evaluate_and_save
from mazerl.ppo import train_curriculum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes-per-level', type=int, default=1500)
    ap.add_argument('--rollout-len', type=int, default=2048)
    ap.add_argument('--loop-prob', type=float, default=0.0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out-dir')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = args.out_dir or f'runs/ppo_seed{args.seed}'
    os.makedirs(out_dir, exist_ok=True)

    history, curriculum, trainer = train_curriculum(
        curriculum=[5, 7, 9, 11],
        episodes_per_level=args.episodes_per_level,
        rollout_len=args.rollout_len,
        seed=args.seed,
        loop_prob=args.loop_prob,
        log_every=250,
    )
    torch.save(trainer.model.state_dict(), os.path.join(out_dir, 'model.pt'))
    with open(os.path.join(out_dir, 'history.json'), 'w') as f:
        json.dump({'args': vars(args), 'total_steps': history['total_steps'],
                   'wall_time': history['wall_time'],
                   'successes': history['successes'],
                   'rewards': history['rewards']}, f)

    evaluate_and_save(trainer.model, out_dir, f'ppo seed {args.seed}',
                      obs_dim=max(curriculum) ** 2)


if __name__ == '__main__':
    main()
