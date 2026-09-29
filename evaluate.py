"""
Evaluate a policy on a fixed test-maze set.

    python3 evaluate.py --policy ppo --ckpt results/ppo_maze_model_v3.pt
    python3 evaluate.py --policy ppo --ckpt runs/ppo_seed0/model.pt --sample
    python3 evaluate.py --policy oracle --test-set loops10
    python3 evaluate.py --policy random --out results/eval/random.json

Test sets live in data/ and are generated on first use from TEST_SETS.
"""

import argparse
import json
import os

from mazerl.evaluation import (ModelPolicy, OraclePolicy, RandomPolicy,
                               evaluate, format_table, load_ppo_policy,
                               load_test_set, make_test_set, save_test_set)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# name → make_test_set kwargs. Seeds differ from any training seed.
TEST_SETS = {
    'perfect': dict(sizes=(5, 7, 9, 11), n_per_size=200, seed=12345),
    'loops10': dict(sizes=(5, 7, 9, 11), n_per_size=200, seed=23456,
                    loop_prob=0.1),
    # random start (goal = BFS-furthest from it): with the fixed (1,1) start an
    # optimistic planner on partial observations is already optimal
    'perfect_rs': dict(sizes=(5, 7, 9, 11), n_per_size=200, seed=34567,
                       random_start=True),
}


def get_test_set(name):
    path = os.path.join(DATA_DIR, f'test_{name}.npz')
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        save_test_set(make_test_set(**TEST_SETS[name]), path)
        print(f"Created test set → {path}")
    return load_test_set(path)


def evaluate_and_save(model, out_dir, label, obs_dim=121, make_policy=None,
                      test_sets=None):
    """Greedy + sampled evaluation on every test set → out_dir/eval_*.json.

    `make_policy(sample)` overrides the default full-observation ModelPolicy.
    """
    for name in (test_sets or TEST_SETS):
        for sample, suffix in [(False, ''), (True, '_sampled')]:
            policy = (make_policy(sample) if make_policy is not None
                      else ModelPolicy(model, obs_dim=obs_dim, sample=sample))
            results = evaluate(policy, get_test_set(name))
            print(format_table(results, f"[{label}] test_{name}{suffix}"))
            with open(os.path.join(out_dir, f'eval_{name}{suffix}.json'), 'w') as f:
                json.dump({'policy': out_dir, 'test_set': name, 'sampled': sample,
                           'results': results}, f, indent=2)


def build_policy(kind, ckpt=None, sample=False):
    if kind == 'ppo':
        return load_ppo_policy(ckpt, sample=sample)
    if kind == 'oracle':
        return OraclePolicy()
    if kind == 'random':
        return RandomPolicy(seed=0)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', choices=['ppo', 'oracle', 'random'], default='ppo')
    ap.add_argument('--ckpt')
    ap.add_argument('--test-set', choices=list(TEST_SETS), default='perfect')
    ap.add_argument('--sample', action='store_true',
                    help='sample actions from the policy instead of argmax')
    ap.add_argument('--out', help='write metrics JSON here')
    args = ap.parse_args()

    test_set = get_test_set(args.test_set)
    results = evaluate(build_policy(args.policy, args.ckpt, args.sample), test_set)
    label = args.ckpt if args.policy == 'ppo' else args.policy
    if args.sample:
        label += ' (sampled)'
    print(format_table(results, f"[{label}] on test_{args.test_set}"))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump({'policy': label, 'test_set': args.test_set,
                       'results': results}, f, indent=2)


if __name__ == '__main__':
    main()
