"""
Behavior Cloning and DAgger from the BFS expert, for one seed.

    python3 train_imitation.py --seed 0

Runs, all on perfect (DFS) mazes of sizes 5/7/9/11, obs padded to 11×11:
  bc<N>   — BC on N expert demos per size, for each N in --bc-demos
  dagger  — BC on --dagger-init demos per size, then DAgger iterations
            (β = 0.5^(i+1), --dagger-rollouts learner rollouts per size each)
            until the dataset reaches the label count of the largest BC run,
            so DAgger and that BC run are compared at an equal label budget.

Each run writes runs/<name>_seed<S>/{model.pt, curve.json, eval_*.json}.
curve.json tracks labels vs. validation success (seed-777 mazes, never the
test sets); the reported model is always the final one, not the best on val.
"""

import argparse
import json
import os
import random

import torch

from evaluate import evaluate_and_save
from mazerl.evaluation import ModelPolicy, evaluate, make_test_set
from mazerl.imitation import (Dataset, collect_dagger_states,
                              collect_expert_demos, train_bc)
from mazerl.ppo import ActorCritic, set_seed

SIZES = [5, 7, 9, 11]
OBS_DIM = 121


def val_success(model, val_set):
    r = evaluate(ModelPolicy(model, OBS_DIM), val_set)
    return {s: r[s]['success'] for s in SIZES}


def save_run(name, seed, model, curve):
    out_dir = f'runs/{name}_seed{seed}'
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
    with open(os.path.join(out_dir, 'curve.json'), 'w') as f:
        json.dump(curve, f, indent=2)
    evaluate_and_save(model, out_dir, f'{name} seed {seed}', obs_dim=OBS_DIM)


def run_bc(n_demos, args, val_set):
    set_seed(args.seed)
    ds = collect_expert_demos(Dataset(OBS_DIM), SIZES, n_demos,
                              random.Random(args.seed * 1000 + 1))
    model = ActorCritic(OBS_DIM, 4, hidden=256)
    _, losses, accs = train_bc(model, ds, epochs=args.bc_epochs)
    curve = [{'labels': len(ds), 'train_loss': losses[-1], 'train_acc': accs[-1],
              'val_success': val_success(model, val_set)}]
    print(f"bc{n_demos}: labels={len(ds)} acc={accs[-1]:.3f} val={curve[-1]['val_success']}",
          flush=True)
    save_run(f'bc{n_demos}', args.seed, model, curve)
    return len(ds)


def run_dagger(budget, args, val_set):
    set_seed(args.seed)
    rng = random.Random(args.seed * 1000 + 1)  # same initial demos as bc<init>
    ds = collect_expert_demos(Dataset(OBS_DIM), SIZES, args.dagger_init, rng)
    model = ActorCritic(OBS_DIM, 4, hidden=256)
    opt, _, accs = train_bc(model, ds, epochs=args.bc_epochs)
    curve = [{'iter': 0, 'labels': len(ds), 'beta': 1.0, 'train_acc': accs[-1],
              'val_success': val_success(model, val_set)}]
    it = 0
    while len(ds) < budget:
        beta = 0.5 ** (it + 1)
        rollout_succ = collect_dagger_states(ds, model, SIZES, args.dagger_rollouts,
                                             rng, beta)
        opt, _, accs = train_bc(model, ds, epochs=args.dagger_epochs, optimizer=opt)
        it += 1
        curve.append({'iter': it, 'labels': len(ds), 'beta': beta,
                      'rollout_success': rollout_succ, 'train_acc': accs[-1],
                      'val_success': val_success(model, val_set)})
        print(f"dagger it={it}: labels={len(ds)} beta={beta:.3f} "
              f"val={curve[-1]['val_success']}", flush=True)
    save_run('dagger', args.seed, model, curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bc-demos', type=int, nargs='+', default=[1000, 2000, 4000])
    ap.add_argument('--bc-epochs', type=int, default=30)
    ap.add_argument('--dagger-init', type=int, default=1000)
    ap.add_argument('--dagger-rollouts', type=int, default=500)
    ap.add_argument('--dagger-epochs', type=int, default=10)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    val_set = make_test_set(n_per_size=100, seed=777)
    budgets = [run_bc(n, args, val_set) for n in args.bc_demos]
    run_dagger(max(budgets), args, val_set)


if __name__ == '__main__':
    main()
