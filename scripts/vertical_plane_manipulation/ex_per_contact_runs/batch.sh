#!/bin/bash
# Runs every coupling on every case, one at a time, then the current planner on the cases without a wall.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_per_contact_runs
for case in pivot_one_finger slide_box pivot_two_fingers pivot_against_wall_one_finger pivot_against_wall_two_fingers; do
  for c in linear second_moments pairs pairs_with_table_program pairs_with_table_program_second_moments; do
    echo "== $c $case $(date +%H:%M:%S)"
    ./run.sh $c $case 2>&1 | grep -E "relaxation|best|peak|real|Error|error"
  done
done
cd ../ex_per_contact
for case in slide_box pivot_two_fingers; do
  echo "== current $case $(date +%H:%M:%S)"
  PYTHONPATH=.:scripts/vertical_plane_manipulation /usr/bin/time -l .venv/bin/python ../ex_per_contact_runs/current.py $case > ../ex_per_contact_runs/current_$case.log 2>&1
  grep -E "graph success|best|peak|real" ../ex_per_contact_runs/current_$case.log
done
echo "== done $(date +%H:%M:%S)"
