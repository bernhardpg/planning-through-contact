"""Runs plan_cases_with_graph.main, the current planner, with 2 MOSEK threads, 100 sampled sequences
and the cases on the command line, each "case" or "case:num_segments"."""
import sys

import cases
import plan_cases_with_graph
from plan_cases_per_contact import with_num_segments

names = sys.argv[1:]
selected = [with_num_segments(name) for name in names]
plan_cases_with_graph.all_cases = lambda: selected
plan_cases_with_graph.NUM_MOSEK_THREADS = 2
plan_cases_with_graph.NUM_SAMPLED_PATHS = 100
sys.argv = [sys.argv[0]] + [case.name for case in selected]
plan_cases_with_graph.main()
