#!/bin/bash
# The table-edge cases with (d) and (b), then the current planner, one at a time, started beside batch3.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_per_contact_runs
run() { echo "== $1 $2 $(date +%H:%M:%S)"; ./run.sh $1 $2 2>&1 | grep -E "relaxation|best|peak|real|Error|error"; }
for case in pick_up_card:5 pick_up_box:7 pick_up_card:6; do
  for c in pairs_with_table_program pairs; do run $c $case; done
done
cd ../ex_per_contact
for case in pick_up_card:5 pick_up_box:7 pick_up_card:6; do
  echo "== current $case $(date +%H:%M:%S)"
  log=../ex_per_contact_runs/current4_${case/:/_}.log
  PYTHONPATH=.:scripts/vertical_plane_manipulation /usr/bin/time -l .venv/bin/python ../ex_per_contact_runs/current.py $case > $log 2>&1
  grep -E "graph success|best:|peak|real|Error" $log
done
echo "== done $(date +%H:%M:%S)"
