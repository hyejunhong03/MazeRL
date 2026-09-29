#!/bin/bash
# Runs the stage-2 job list 7 at a time; one log per job in runs/logs/.
cd "$(dirname "$0")/../.."
xargs -P 7 -I{} bash -c 'args="{}"; log="runs/logs/ft_$(echo $args | tr -d " -" | tr -c "a-z0-9_\n" "_").log"; python3 train_finetune.py $args > "$log" 2>&1; echo "done: $args (exit $?)"' < runs/logs/ft_jobs.txt
echo ALL_DONE
