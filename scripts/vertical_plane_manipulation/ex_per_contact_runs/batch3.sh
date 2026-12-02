#!/bin/bash
# Runs the wall cases with two fingers, then the table-edge cases, one at a time.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_per_contact_runs
run() { echo "== $1 $2 $(date +%H:%M:%S)"; ./run.sh $1 $2 2>&1 | grep -E "relaxation|best|peak|real|Error|error"; }
for c in pairs_with_table_program pairs linear; do run $c pivot_against_wall_two_fingers; done
for case in pick_up_card:6 pick_up_card:5 pick_up_box:7; do
  for c in pairs_with_table_program pairs; do run $c $case; done
done
cd ../ex_per_contact
for case in pick_up_card:6 pick_up_card:5 pick_up_box:7; do
  echo "== current $case $(date +%H:%M:%S)"
  log=../ex_per_contact_runs/current_${case/:/_}.log
  PYTHONPATH=.:scripts/vertical_plane_manipulation /usr/bin/time -l .venv/bin/python ../ex_per_contact_runs/current.py $case > $log 2>&1
  grep -E "graph success|best:|peak|real|Error" $log
done
echo "== done $(date +%H:%M:%S)"
