"""
Stage 2: PPO fine-tuning of BC policies vs. PPO from scratch, for one seed.

    python3 train_finetune.py --seed 0 --variant scratch
    python3 train_finetune.py --seed 0 --variant warmup_kl --init bc1000

All variants train on a mixed stream of 5/7/9/11 mazes (size drawn per
episode, no curriculum) for --steps environment steps.

  scratch    random init, PPO v3 hyperparameters (lr 5e-4, entropy 0.05)
  naive      BC init (runs/<init>_seed<S>/model.pt), fine-tune hyperparameters
             (lr 1e-4, entropy 0.01), critic starts untrained
  warmup     naive + critic-only updates for the first --warmup-steps
  warmup_kl  warmup + kl_coef · KL(π_BC ‖ π) penalty

Writes runs/ft_<init>_<variant>_seed<S>/ (or ft_scratch_seed<S>/) with
model.pt, curve.json (validation success over steps, seed-777 mazes) and
eval_*.json on the test sets.
"""

import argparse
import copy
import json
import os
import random

import torch

from evaluate import evaluate_and_save
from mazerl.evaluation import ModelPolicy, evaluate, make_test_set
from mazerl.ppo import PPOTrainer, set_seed, train_mixed

OBS_DIM = 121
SIZES = (5, 7, 9, 11)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', choices=['scratch', 'naive', 'warmup', 'warmup_kl'],
                    required=True)
    ap.add_argument('--init', default='bc1000', help='BC run name to start from')
    ap.add_argument('--steps', type=int, default=1_000_000)
    ap.add_argument('--warmup-steps', type=int, default=100_000)
    ap.add_argument('--kl-coef', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--ent-coef', type=float, default=0.01)
    ap.add_argument('--separate-critic', action='store_true',
                    help='critic gets its own MLP instead of sharing the backbone')
    ap.add_argument('--shaping-coef', type=float, default=0.1,
                    help='Manhattan shaping weight (0 = goal/wall/step rewards only)')
    ap.add_argument('--tag', default='', help='suffix for the run name')
    ap.add_argument('--eval-every', type=int, default=100_000)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out-dir')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)

    if args.variant == 'scratch':
        name = f'ft_scratch{args.tag}_seed{args.seed}'
        trainer = PPOTrainer(OBS_DIM, 4, lr=5e-4, ent_coef=0.05, hidden=256,
                             separate_critic=args.separate_critic)
        warmup = 0
    else:
        name = f'ft_{args.init}_{args.variant}{args.tag}_seed{args.seed}'
        state = torch.load(f'runs/{args.init}_seed{args.seed}/model.pt',
                           map_location='cpu')
        ref = None
        if args.variant == 'warmup_kl':
            trainer_ref = PPOTrainer(OBS_DIM, 4, hidden=256)
            trainer_ref.model.load_state_dict(state)
            ref = trainer_ref.model.eval()
            for p in ref.parameters():
                p.requires_grad_(False)
        trainer = PPOTrainer(OBS_DIM, 4, lr=args.lr, ent_coef=args.ent_coef,
                             hidden=256, ref_model=ref,
                             kl_coef=args.kl_coef if ref is not None else 0.0,
                             separate_critic=args.separate_critic)
        if args.separate_critic:  # BC checkpoint's critic head doesn't fit; keep it fresh
            state = {k: v for k, v in state.items() if not k.startswith('critic_head')}
        missing, unexpected = trainer.model.load_state_dict(copy.deepcopy(state),
                                                            strict=False)
        assert not unexpected and all(k.startswith('critic_head') for k in missing)
        warmup = 0 if args.variant == 'naive' else args.warmup_steps
    out_dir = args.out_dir or f'runs/{name}'
    os.makedirs(out_dir, exist_ok=True)

    val_set = make_test_set(n_per_size=50, seed=777)

    def eval_fn(model):
        out = {}
        for sample, key in [(False, 'val_greedy'), (True, 'val_sampled')]:
            r = evaluate(ModelPolicy(model, OBS_DIM, sample=sample), val_set)
            out[key] = {s: r[s]['success'] for s in SIZES}
        print(f"  [val] greedy {out['val_greedy']} sampled {out['val_sampled']}",
              flush=True)
        return out

    history = train_mixed(trainer, SIZES, total_steps=args.steps,
                          critic_warmup_steps=warmup,
                          shaping_coef=args.shaping_coef,
                          rng=random.Random(args.seed * 1000 + 2),
                          eval_every=args.eval_every, eval_fn=eval_fn)

    torch.save(trainer.model.state_dict(), os.path.join(out_dir, 'model.pt'))
    with open(os.path.join(out_dir, 'curve.json'), 'w') as f:
        json.dump({'args': vars(args), 'curve': history['curve'],
                   'wall_time': history['wall_time']}, f, indent=2)
    evaluate_and_save(trainer.model, out_dir, name, obs_dim=OBS_DIM)


if __name__ == '__main__':
    main()
