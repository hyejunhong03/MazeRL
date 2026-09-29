#!/bin/bash
# Runs the stage-4 encoding-control jobs 7 at a time; one log per job in runs/logs/.
cd "$(dirname "$0")/../.."
xargs -P 7 -I{} bash -c 'args="{}"; log="runs/logs/po_$(echo $args | tr -d " -" | sed "s/seed\([0-9]\)obs/s\1_/").log"; python3 train_partial.py $args > "$log" 2>&1; echo "done: $args (exit $?)"' < runs/logs/po2_jobs.txt
echo ALL_DONE
