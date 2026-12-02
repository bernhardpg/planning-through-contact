#!/bin/bash
# Runs the remaining couplings and cases of batch.sh, one at a time.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_per_contact_runs
run() { echo "== $1 $2 $(date +%H:%M:%S)"; ./run.sh $1 $2 2>&1 | grep -E "relaxation|best|peak|real|Error|error"; }
run pairs_with_table_program_second_moments pivot_two_fingers
for c in pairs pairs_with_table_program pairs_with_table_program_second_moments; do run $c pivot_against_wall_one_finger; done
for c in linear pairs_with_table_program pairs pairs_with_table_program_second_moments; do run $c pivot_against_wall_two_fingers; done
cd ../ex_per_contact
for case in slide_box pivot_two_fingers; do
  echo "== current $case $(date +%H:%M:%S)"
  PYTHONPATH=.:scripts/vertical_plane_manipulation /usr/bin/time -l .venv/bin/python ../ex_per_contact_runs/current.py $case > ../ex_per_contact_runs/current_$case.log 2>&1
  grep -E "graph success|best|peak|real" ../ex_per_contact_runs/current_$case.log
done
echo "== done $(date +%H:%M:%S)"
