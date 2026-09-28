"""
Aggregate eval JSONs across seeds (mean ± std).

    python3 summarize.py runs/ppo_seed*/eval_perfect.json
"""

import json
import sys

from mazerl.evaluation import aggregate, format_table


def main():
    paths = sys.argv[1:]
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append({int(k): v for k, v in json.load(f)['results'].items()})
    print(format_table(aggregate(runs), f"{len(runs)} runs: " + ", ".join(paths)))


if __name__ == '__main__':
    main()
