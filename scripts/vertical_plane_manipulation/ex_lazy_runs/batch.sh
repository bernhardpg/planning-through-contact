#!/bin/zsh
# Runs each line of the given file (case and options) one at a time, with peak memory.
cd /private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad/ex_lazy
while read -r line; do
  [[ -z "$line" ]] && continue
  tag=$(echo $line | tr ' =' '_-')
  echo "START $line $(date +%H:%M:%S)"
  PYTHONPATH=.:scripts/vertical_plane_manipulation /usr/bin/time -l .venv/bin/python ../ex_lazy_runs/run_case.py ${=line} > ../ex_lazy_runs/logs/$tag.log 2>&1
  echo "END $line $(date +%H:%M:%S) exit $?"
done < $1
