#!/bin/bash
# Runs the stage-3 job list 7 at a time; one log per job in runs/logs/.
cd "$(dirname "$0")/../.."
xargs -P 7 -I{} bash -c 'args="{}"; log="runs/logs/demo_$(echo $args | awk "{print \$4\"_seed\"\$2}").log"; python3 train_demos.py $args > "$log" 2>&1; echo "done: $args (exit $?)"' < runs/logs/demo_jobs.txt
echo ALL_DONE
