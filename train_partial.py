"""
Stage 4: learning under partial observation.

    python3 train_partial.py --seed 0 --obs map --expert optimistic
    python3 train_partial.py --seed 0 --obs map --expert privileged --dagger
    python3 train_partial.py --seed 0 --obs local --ppo

Imitation runs (default) train on perfect 5/7/9/11 mazes with a RANDOM start:
with the original fixed (1,1) start an optimistic planner that only sees a
5×5 window already follows the shortest path in every maze, so partial
observation would add no difficulty.

  --obs      full | fullmap (whole maze, map encoding) | local (5×5 window +
             goal offset) | map (remembered 5×5 views)
  --expert   privileged (full-map BFS) | optimistic (free-space planner on
             the remembered map; realisable by a map student)
  BC:        --demos expert demos per size
  --dagger:  BC on --dagger-init demos, then β-mixture DAgger iterations until
             the label count reaches that of BC with --demos
  --ppo:     PPO v3 curriculum (fixed start, original env) with this
             observation — the re-implementation of the lost v5 experiment

Writes runs/po_<obs>_<expert|ppo>[_dagger]_seed<S>/.
"""

import argparse
import json
import os
import random

import torch

from evaluate import evaluate_and_save
from mazerl.imitation import Dataset, train_bc
from mazerl.partial import (Expert, FullView, PartialPolicy,
                            collect_partial_dagger, collect_partial_demos,
                            make_obs_model)
from mazerl.ppo import ActorCritic, set_seed, train_curriculum

SIZES = [5, 7, 9, 11]


def save(model, obs_kind, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    evaluate_and_save(
        model, out_dir, out_dir,
        make_policy=lambda sample: PartialPolicy(model, make_obs_model(obs_kind),
                                                 sample=sample))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--obs', choices=['full', 'fullmap', 'local', 'map'], required=True)
    ap.add_argument('--fixed-start', action='store_true',
                    help='train on the original (1,1) start instead of random starts')
    ap.add_argument('--expert', choices=['privileged', 'optimistic'],
                    default='privileged')
    ap.add_argument('--demos', type=int, default=4000)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--dagger', action='store_true')
    ap.add_argument('--dagger-init', type=int, default=1000)
    ap.add_argument('--dagger-rollouts', type=int, default=500)
    ap.add_argument('--dagger-epochs', type=int, default=10)
    ap.add_argument('--ppo', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    assert not (args.dagger and args.fixed_start), 'DAgger rollouts use random starts'
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    obs_model = make_obs_model(args.obs)

    if args.ppo:
        out_dir = f'runs/po_{args.obs}_ppo_seed{args.seed}'
        history, _, trainer = train_curriculum(
            curriculum=SIZES, episodes_per_level=1500, rollout_len=2048,
            seed=args.seed, obs_model=obs_model, log_every=250)
        last50 = {s: sum(v[-50:]) / 50 for s, v in history['successes'].items()}
        save(trainer.model, args.obs, out_dir,
             {'args': vars(args), 'train_success_last50': last50,
              'total_steps': history['total_steps']})
        return

    expert = Expert(args.expert)
    rng = random.Random(args.seed * 1000 + 1)
    model = ActorCritic(obs_model.dim, 4, hidden=256)
    ds = Dataset(obs_model.dim)
    n_init = args.dagger_init if args.dagger else args.demos
    collect_partial_demos(ds, obs_model, expert, SIZES, n_init, rng,
                          random_start=not args.fixed_start)
    opt, _, accs = train_bc(model, ds, epochs=args.epochs)
    curve = [{'labels': len(ds), 'train_acc': accs[-1]}]
    print(f"BC: labels={len(ds)} acc={accs[-1]:.3f}", flush=True)

    if args.dagger:
        # label budget = number of steps plain BC with --demos would have used
        budget = collect_partial_demos(Dataset(121), FullView(), Expert(args.expert),
                                       SIZES, args.demos,
                                       random.Random(args.seed * 1000 + 1))
        it = 0
        while len(ds) < budget:
            beta = 0.5 ** (it + 1)
            succ = collect_partial_dagger(ds, model, obs_model, expert, SIZES,
                                          args.dagger_rollouts, rng, beta)
            opt, _, accs = train_bc(model, ds, epochs=args.dagger_epochs,
                                    optimizer=opt)
            it += 1
            curve.append({'iter': it, 'labels': len(ds), 'beta': beta,
                          'rollout_success': succ, 'train_acc': accs[-1]})
            print(f"DAgger it={it}: labels={len(ds)}/{budget} rollout_succ={succ:.2f} "
                  f"acc={accs[-1]:.3f}", flush=True)

    name = (f"po_{args.obs}_{args.expert}{'_dagger' if args.dagger else ''}"
            f"{'_fixedstart' if args.fixed_start else ''}")
    save(model, args.obs, f'runs/{name}_seed{args.seed}',
         {'args': vars(args), 'curve': curve})


if __name__ == '__main__':
    main()
