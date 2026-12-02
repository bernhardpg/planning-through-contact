#!/bin/bash
# Usage: run.sh <coupling> <case> ...  Runs the per-contact planner and logs output with peak memory.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_per_contact
log=../ex_per_contact_runs/$1_$2_$(date +%H-%M-%S).log
PYTHONPATH=.:scripts/vertical_plane_manipulation /usr/bin/time -l .venv/bin/python scripts/vertical_plane_manipulation/plan_cases_per_contact.py "$@" > $log 2>&1
grep -vE "^ *[0-9]+ +(average|page|swaps|block|messages|signals|voluntary|involuntary|instructions|cycles)" $log | grep -v "sampled:"
