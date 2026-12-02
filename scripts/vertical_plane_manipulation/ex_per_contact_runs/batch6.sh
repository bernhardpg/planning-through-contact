#!/bin/bash
# Wall cases with the sets per table and wall state, and (d) with the tie, after adding sliding pivots.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_per_contact_runs
run() { echo "== $1 $2 $(date +%H:%M:%S)"; ./run.sh $1 $2 2>&1 | grep -E "relaxation|ties left|best|peak|real|Error|error"; }
run sets_per_table_and_wall_state pivot_against_wall_two_fingers
run pairs_with_table_program_tie_across_segments pivot_against_wall_two_fingers
run sets_per_table_and_wall_state pivot_against_wall_one_finger
echo "== done $(date +%H:%M:%S)"
