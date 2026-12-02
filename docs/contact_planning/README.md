# Scaling planning through contact (experimental)

This line of work is experimental. It lives on the branch `experimental/contact-planning-scaling`,
which is never merged as a whole. Parts that prove useful go to `main` as separate PRs.

## Question

Can the convex relaxations of the published planar pushing planner (RSS 2024) be made fast enough,
and be organized so that they scale, to plan for several fingers and for objects on a table in a
vertical plane with gravity, such as pivoting a box or picking up a card over the table's edge?

## Where the code is

| part | code | note |
|---|---|---|
| speed of the published Push-T relaxation | `convex_relaxation/band_sparse_semidefinite_relaxation.py` flags, `scripts/experiments/run_tee_relaxation_variants.py` | `docs/notes/push_t_relaxation_constraints.pdf` |
| separating hyperplane and regions of finger positions (did not work) | `planning/planar/separating_hyperplane_*.py`, `scripts/separating_hyperplane_pushing/` | `docs/notes/separating_hyperplane_pushing.pdf` |
| several fingers, one time-expanded graph per finger | `planning/planar/multi_finger_pushing*.py`, `planning/planar/time_expanded_graph.py`, `scripts/multi_finger_pushing/` | `docs/notes/time_expanded_finger_graphs.pdf` |
| an object on a table in a vertical plane | `planning/planar/vertical_plane_manipulation*.py`, `convex_relaxation/equality_coordinate_moment_relaxation.py`, `scripts/vertical_plane_manipulation/` | `docs/notes/vertical_plane_manipulation.pdf` |
| the graph over states with sliding, overhanging and several fingers | `planning/planar/vertical_plane_manipulation_time_expanded.py`, `scripts/vertical_plane_manipulation/plan_cases_with_graph.py` | `docs/notes/vertical_plane_manipulation.pdf`, section "The graph's tightness with sliding and several fingers" |
| stacking boxes in the vertical plane | `planning/planar/vertical_plane_stacking.py`, `scripts/vertical_plane_manipulation/stack_boxes.py` | `docs/notes/stacking_boxes.pdf` |
| a cube pivoted in 3D, with two fingers and resting on a corner | `planning/spatial/`, `scripts/spatial_manipulation/` | `docs/notes/spatial_pivot.pdf` |
| the graph over the cube's states in 3D | `planning/spatial/spatial_manipulation_time_expanded.py`, `scripts/spatial_manipulation/plan_with_graph.py` | `docs/notes/spatial_pivot.pdf`, section "The graph in 3D" |

Paths are under `planning_through_contact/` unless they start with `scripts/` or `docs/`.

## How to run

From the repo root, with `.venv/bin/python` and `PYTHONPATH=.`:

- `scripts/multi_finger_pushing/rotate_box.py`: two fingers move a box on the table to 8 targets.
- `scripts/vertical_plane_manipulation/solve_cases.py`: the test cases of `cases.py`, each a fixed
  sequence of states, with three relaxations. Add `scripts/vertical_plane_manipulation` to
  `PYTHONPATH`.
- `scripts/vertical_plane_manipulation/plan_cases_with_graph.py`: the graph over states, which
  chooses the sequences itself, on the test cases of `cases.py`, a box, a card, a
  triangle, a hexagon and a trapezoid.
- `scripts/spatial_manipulation/plan_with_graph.py [--two-fingers] [case[=T] ...]`: the graph over
  the cube's states on the 3D cases. Add `scripts/spatial_manipulation` to `PYTHONPATH`.
- `scripts/vertical_plane_manipulation/make_eval_page.py <run folder>`: an interactive page of a
  run of `solve_cases.py`, `plan_cases_with_graph.py` or `stack_boxes.py`.
