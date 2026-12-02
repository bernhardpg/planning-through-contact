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
  chooses the sequences itself, on the five test cases.
- `scripts/spatial_manipulation/plan_with_graph.py [--two-fingers] [case[=T] ...]`: the graph over
  the cube's states on the 3D cases. Add `scripts/spatial_manipulation` to `PYTHONPATH`.
- `scripts/vertical_plane_manipulation/make_eval_page.py <run folder>`: an interactive page of a
  run of `solve_cases.py`, `plan_cases_with_graph.py` or `stack_boxes.py`.

## Status and next steps

### Handover, 2026-12-02 evening

- On the line (reviewed), newest first: 3cd503a object first in 3D, a516816 object first in 2D,
  5f428d9 the wall-state filter, b2853dd the wall in the vertical plane, 6b996ce the finger rules.
- Pushed snapshot branches, unreviewed, not on the line:
  - `experimental/contact-distance-to-object-cost` (540dce0): the old planar pushing paper's
    reciprocal-distance cost for free fingers, as rotated cones (2×2 PSD blocks in the relaxation),
    in 2D. Pivot one finger: free clearance 0 → 0.023 m, U 65.71 → 66.22. Pivot two fingers: U
    33.51 → 34.16. Parameters `distance_to_object` and `distance_to_object_weight` (name to confirm).
  - `experimental/contact-3d-distance-to-object-cost-snapshot` (dd954ab): the same cost in 3D, in
    progress when the session ended.
  - `experimental/contact-3d-scenarios-snapshot` (3c91c97): new two-finger 3D cases. Pivot x then
    y then x: U 165.34, gap 2.8 %. Tip onto a corner and turn about it: U 90.53, gap 17.8 %.
  - `experimental/contact-3d-wall-snapshot` (dfbf72b): a wall in the 3D box planner, sticking
    contacts only, in progress. Check its state counts before running it.
  - `experimental/contact-animation` (13e2658): the Blender renderer with box fade and fade back,
    orbiting camera, table forces, goal footprint, forces linear within one contact mode (box state
    and every finger state unchanged) and arrows of fixed width. Friction cones in the flat 2D
    renderer.
- Timing format agreed with the user. Report MOSEK and rounding time, never build time:
  coarse solves | coarse MOSEK | fine solves | fine MOSEK | rounding steps | restriction MOSEK per
  step, mean / median | SNOPT per step, mean / median | rounding wall time | U. The caption gives
  the number of rounding processes.
- Results with the finger rules. All runs stopped at the first object sequence:

  | case | coarse MOSEK | fine MOSEK | rounding wall | U (current planner U) | coarse L, gap |
  |---|---|---|---|---|---|
  | 2D pivot, 1 finger | 0.36 s | 0.19 s | 0.76 s | 65.71 (65.71) | 42.12, 36 % |
  | 2D pivot, 2 fingers | 0.54 s | 1.09 s | 1.01 s | 33.51 (33.51) | 32.16, 4 % |
  | 2D card | 1.25 s | 1.14 s | 1.11 s | 0.8979 (0.7972) | 0.5732, 36 % |
  | 2D wall, 2 fingers | 19.6 s | 3.41 s | 2.13 s | 30.14 (35.88 without rules) | 22.05, 27 % |
  | 3D corner, 1 finger | 30.4 s | 1.8 s | 6.2 s | 97.41 (82.63 without rules) | 33.18, 66 % |
  | 3D flip, 1 finger | 15.2 s | 2.4 s | 5.1 s | 128.04 | 86.90, 32 % |
  | 3D corner, 2 fingers | 28.0 s | 25.9 s | 8.5 s | 33.86 (current graph never finished) | 28.17, 17 % |

- The coarse bound is loose with one finger, because its push set lets the fingers push from places
  no finger reaches: near the table while the box pivots, and several points of a face at once. The
  fine relaxation for the chosen sequence is nearly tight (pivot 65.71 against 65.71).
- Next steps, in order:
  1. Review and land the distance-to-object cost (2D, then 3D) on the line.
  2. Finish the 3D wall: state counts, then one finger, then two.
  3. Review and land the 3D scenarios and the Blender renderer (the animation branch).
  4. Run the current planner on the 2D wall with the finger rules, for a fair comparison.
  5. Tighten the coarse level: the finger-table constraint, and one contact point per finger and
     segment.
  6. 3D friction is a four-sided pyramid, |tᵢᵀf| ≤ μ nᵀf, which allows up to μ√2 of friction on
     the diagonals. Replacing it with the cone ‖f_t‖ ≤ μ f_n is not decided.
  7. Open from the landing review: the type-check errors from `list[Hashable]` in
     time_expanded_graph.py (a generic type variable fixes them), whether the two wall cases should
     end with corner 1 or the top face against the wall, and sharing the near-copies of the 2D and
     3D planners.
  8. Later: the coarse wall's moment-matrix sizes, and MOSEK's `MSK_IPAR_INTPNT_SOLVE_FORM` set to
     dual (deferred by the user). Only `band_sparse_semidefinite_relaxation.py` (the Push-T speed
     flags) touches code on `main`.
- Media: `SCRIPT_OUTPUTS/handover_2026-12-02/` in this repo (untracked). The final Blender video of
  the two-finger corner rotation is `blender_3d_two_finger_corner_fade_orbit/video.mp4`, with
  `video_more_shadow.mp4` (darker shadows) next to it. Its settings: camera sweep 75°, fade start
  0.09, fade duration 0.5 s, fade back 0.8, alpha 0.35, table forces and goal footprint on, finger
  traces hidden (path_alpha 0).

State on 2026-12-02. The line's head is 6b996ce. Snapshot branches are unreviewed.

- `scratchpad/` is
  `/private/tmp/claude-501/-Users-bernhardpg-development-motion-planning-relaxations/37e78ebc-ec5d-42a0-af7d-c75b6905e999/scratchpad`.
  A reboot can wipe it, so run folders cited there may be gone.
- L is the graph's lower bound, U the best rounded plan's cost, and the gap is (U − L)/U.
- The log of the overnight work is `docs/contact_planning/handoff_2026-12-01.md` (untracked).
- Copies of the videos and figures are in
  `/Users/bernhardpg/development/presentations/2026_12_planning_through_contact/`.

### Start here

1. The method: a graph over the object's states (and the fingers' contact faces) in each time
   segment, with one convex relaxation (a moment or semidefinite relaxation) per set. The graph's
   solution gives L, and rounding its flows to state sequences gives plans and U.
2. Read `docs/notes/vertical_plane_manipulation.pdf` (2D), then `docs/notes/spatial_pivot.pdf`
   (3D, section "The graph in 3D").
3. Run, from the repo root, with `PYTHONPATH=.:scripts/<folder>` and `.venv/bin/python`:
   - `scripts/vertical_plane_manipulation/plan_cases_with_graph.py`: the 2D graph on the test cases.
   - `scripts/spatial_manipulation/plan_with_graph.py [--two-fingers] [case[=T] ...]`: the 3D graph.
   - `plan_object_states_first.py` in either folder, on the object-first branches below.
   - `scripts/vertical_plane_manipulation/make_eval_page.py <run folder>`: a page of a 2D run.
4. Each line of work below has its branch. The draft PR "[DRAFT] [Contact] Scaling planning through
   contact" (#106) lists all of them.

### Object first, 2D (in progress)

- Procedure now:
  1. Coarse: solve the graph over the object's states, with the fingers as one summed push from the
     faces reachable in that state. The force cost is (w/J)‖F‖², a valid relaxation.
  2. Take the flow's sequence, which has been integral, or sample one if the flow is fractional.
  3. Fine: run `plan(object_state_sequence=...)` on it, with parallel rounding and the program cache.
  4. If a plan rounds, stop. The bound is the first coarse L.
  5. Otherwise exclude that sequence with Σ flows on its edges ≤ T and re-solve.
  6. Optional: time after the first plan.
- Results under load, first dive, all four rounded the first sequence (current planner in
  brackets):

  | case | U (current planner) | bound | gap | coarse + fine MOSEK |
  |---|---|---|---|---|
  | pivot one finger | 65.71 (65.71) | 42.12 | 36 % | 0.4 + 0.2 s |
  | pivot two fingers | 33.16 (33.16) | 32.10 | 3.2 % | 0.6 + 1.2 s |
  | card | 0.8981 (0.7972) | 0.5732 | 36 % | 2.1 + 3.7 s |
  | wall | 27.45 (35.88) | 21.99 | 20 % | 144 s under load, 27–50 s idle, + 42 s |

  - Dropping the face lying on the table from the push set did not change L.
  - The likely cause of the loose bound is the push at face corners, which the finger margin should
    fix.
- Branch: `experimental/contact-object-first`, working copy `scratchpad/ex_object_first`. Snapshot
  `experimental/contact-object-first-snapshot` (b939fdf), on daa4e9c plus the wall model 7869008
  and the wall-state filter deef3a3.
- Files: `planning/planar/vertical_plane_manipulation_time_expanded.py`,
  `scripts/vertical_plane_manipulation/plan_object_states_first.py`,
  `scripts/vertical_plane_manipulation/make_object_first_videos.py`.
- Note: `vertical_plane_manipulation.pdf`, section "Planning the object first", on that branch.
- Videos and page: `scratchpad/object_first_videos/index.html`.
- Next: merge the finger rules, with the coarse push set using faces shrunk by the margin, and rerun
  the four cases.

### Object first, 3D (in progress)

- What: the 2D object-first planner for the cube in 3D. The wrench set is written as weights on its
  96 points per finger, since the facet form was too slow.
- Numbers:
  1. Two-finger `rotate_about_corner_onto_face_0`, T = 6: plans in 25 min, U 30.03, coarse L 28.09,
     gap 6.5 %, coarse MOSEK 34 s, 9.5 GB. The current graph did not finish in over 6 h. The
     hand-picked sequence costs 48.68.
  2. One-finger pivot: the same plan as the current graph.
  3. 43 % of the time is ranking neighbours, which the 2D search no longer does.
- Branch: `experimental/contact-object-first-3d`. Snapshot
  `experimental/contact-object-first-3d-snapshot` (2c95499), on daa4e9c.
- Files: `planning/spatial/spatial_manipulation_time_expanded.py`,
  `scripts/spatial_manipulation/plan_object_states_first.py`,
  `scripts/spatial_manipulation/show_cases_in_meshcat.py`.
- Note: `spatial_pivot.pdf`, section "Planning the box first", on that branch. It has the Blender
  command.
- Meshcat files: `scratchpad/ex_object_first_3d/SCRIPT_OUTPUTS/spatial_manipulation/plan_object_states_first/2026-12-02_13-43-06/`.
  Force arrows are 0.15 m/N.
  Copy them before the scratchpad is wiped.
- Next: port the current 2D object first (dive and exclude), after it is on the line. The estimate
  is 3–6 min for the two-finger corner rotation instead of 25 min, because the neighbour ranking is
  gone and the fine level runs one sequence. Render in Blender.

### Finger rules (on the line)

- What, rules decided by the user:
  1. no two fingers in contact with the same face at the same time
  2. the contact point at least a margin from the face ends, the finger radius in the cases
- The margin is a required float field, set in `cases.py` and the tests. One check,
  `VerticalPlaneProblem.allows_contact_faces`, applies rule 1. `plan` raises a `RuntimeError` if no
  sampled sequence obeys rule 1.
- Numbers: one-finger pivot L 55.49 → 64.49, card MOSEK 46.7 → 18.6 s, two-finger pivot U
  33.16 → 33.51. The card's thin faces are unreachable.
- Commit: 6b996ce. Files `planning/planar/vertical_plane_manipulation*.py`,
  `planning/planar/multi_finger_pushing*.py` and their tests.
- Next: merge into object first (step 1 of the handover).

### Wall-state filter (committed on its branch, unreviewed by the user)

- What: `all_object_states` keeps pivoting on corner i with corner w against the wall only when
  some angle makes corner i lowest and corner w rightmost, and then lets the two contacts slide
  only in the same direction and only when w ≠ i. A velocity check per state (an LP over a grid of
  θ) agrees with this rule. No feasible plan is cut, since opposite slidings leave the contact
  points in place and the sticking state holds the same plan.
- Numbers: on the wall with two fingers, the coarse object graph drops from 393 to 273 vertices
  and from 3006 to 2021 edges, and the object states from 169 to 117. The best plan's object
  sequence (U 27.45) passes. The coarse object-first MOSEK time on the wall drops from 65.7 to
  27.3 s, both under load, with the same L and sequence.
- Kept by the user's decision: the states that are possible but may never be worth it, namely not
  touching the table while against the wall (81 vertices of the coarse graph), and pivoting with
  both contacts sliding away from the target (20 vertices).
- Branch: `experimental/contact-wall-state-filter` (deef3a3), on `experimental/contact-wall`.
- Next: bring onto the line with the wall model, reviewed (step 3 of the handover).

### Graph build speed-up (on the line)

- What: batched matrix products in the relaxation module, and pair programs shared across fingers.
- Numbers: card build 112.5 → 66.2 s, two-finger pivot 44.9 → 27.0 s. 80 % of the build is now the
  relaxations and the MOSEK feasibility checks of each set.
- Commit: daa4e9c. Files `convex_relaxation/equality_coordinate_moment_relaxation.py`,
  `planning/planar/vertical_plane_manipulation_time_expanded.py`.
- Next: build the sets in parallel.

### Cut on paths that never slide or lift (on the line)

- What: the 2D graph fakes a 1 to 1.5 cm slide with a small flow on targets that need a slide plus a
  pivot. A cut, valid when every plan must slide or lift, removes paths that do neither.
- Numbers: with the second-moment tie (738f56d), the gap on variants 4 to 7 is 1.2 to 1.7 %,
  against about 22 % without the cut. Variant 4 rounds no sequence.
- Commit: 5c97ac9. Files `planning/planar/vertical_plane_manipulation_time_expanded.py`,
  `scripts/vertical_plane_manipulation/plan_cases_with_graph.py`.
- Note: `vertical_plane_manipulation.pdf`, section "A pivot with a short slide, and a cut on paths
  that never slide or lift".
- Next: find why no sequence of variant 4 rounds. The rounding with the box's states fixed
  (`experimental/contact-rounding-with-fixed-object-states`) rounded it before, at U 43.49.

### Wall in the 2D model

- What: a vertical wall at x = x_w, with face, corner and sliding contacts. Task: tip the box onto
  its right face against the wall.
- Numbers, current planner, two fingers, 7 segments: L 24.69 not optimal, 2 of 11 round, U 35.88
  (hand-picked 90.61), 350 s MOSEK, 17.1 GB, 606 s build. One finger: nothing rounds. 169 object
  states.
- Branch: `experimental/contact-wall` (7869008).
- Note: section "A wall" on that branch.
- Next: bring onto the line with the wall-state filter, reviewed (step 3 of the handover). Object
  first gets U 27.45 on this case.

### One graph per contact, couplings (a) to (d) (dropped)

- What: one graph per contact (table, wall, each finger), coupled through the box's pose and the
  force balance.
- Numbers: (d) was 2.5 to 4 times faster on the table-edge cases, but nothing rounded with the wall.
  The sets per table and wall state reach about 4,000 sets per middle segment.
- Branch: `experimental/contact-per-contact-graphs`, final snapshot 7965ee4.
- Note: section "One graph per contact" on that branch.
- Next: none.

### Branch-and-bound on the box's states (paused)

- What: branch on the box's state per segment (φᵥ = 1 or 0) where flows mix, to raise L. The
  program is built once and each node only changes bounds.
- Numbers: variants 4 to 7 reach gaps of 0.2 to 1.4 % (from 5.7 to 6.0 % at the root) in 3 nodes
  each, about 2 min. The one-finger pivot stays at 15.6 %. The card's row is a placeholder
  (`CARDROW`).
- Branch: `experimental/contact-branch-and-bound` (8540ae1). `scripts/gap_study/branch_and_bound.py`.
- Note: section "Branch-and-bound on the box's states" on that branch.
- Next: likely superseded by the object-first branch-and-bound.

### Lazy combination sets and pruning (paused)

- What: the contact-face sets are added in rounds, only for the combinations the previous round's
  solution uses.
- Numbers: same L as the full graph. Card build 108 → 5 s, MOSEK 53 → 34 s. Three-finger pivot
  build 106 → 16 s, MOSEK 52 → 22 s. Pruning made the card take 76 min.
- Branch: `experimental/contact-lazy-combination-sets` (8488bcc). Options `lazy_contact_face_sets`,
  `prune_with_rounded_cost`, `drop_unreachable_object_states`.
- Note: none.
- Next: rerun on the wall with two fingers, then write a note section.

### Receding-horizon control in Drake (paused, unreviewed)

- What: replans the two-finger pivot at 5 Hz in a Drake simulation, with a fallback that changes
  the state sequence or replans a local graph.
- Numbers: open loop works to 0.8 mm with friction 0.8 μ and a 1 cm margin. The fallback recovers
  30 % less friction (4.7 mm). Pushes fail (21.0 and 11.6 mm).
- Branch: `experimental/contact-receding-horizon-control` (b13ac20).
  `simulation/controllers/vertical_plane_receding_horizon.py`.
- Note: `docs/notes/receding_horizon_control.pdf` on that branch.
- Next: give the fallback sequences that slide the box back.

### Graph-flow video (paused)

- What: `PlanResult` keeps the graph's flows, and a video draws them over the plan.
- Status: `visualize/vertical_plane_graph_animation.py` is half-rewritten and may not run.
- Branch: `experimental/contact-graph-flow-video` (c57cf7e).
- Next: finish the module, then render the card and variant 5.

### Other branches

| branch | what | status |
|---|---|---|
| `experimental/contact-two-segment-sets` (90aace1) | one set per two consecutive segments | one finger: pivot gap 15.8 → 9.5 %, MOSEK 21 s |
| `experimental/contact-rounding-with-fixed-object-states` (470ad81) | re-solve with the box's sequence fixed if nothing rounds | all 8 variants round, card rounding 3 → 66 s |
| `experimental/contact-slide-gap-study` (8afabcb) | where the slide-plus-pivot gap comes from | done, superseded by 5c97ac9 |
| `experimental/contact-one-finger-gap-study` (e454435) | the one-finger pivot's missing product | done |
| `experimental/contact-animation` (c78d9cc) | flat 2D and Blender renderers | works, renders in `scratchpad/anim_batch*` |
| `experimental/contact-convex-polygons` (4fe1977) | triangle, hexagon, trapezoid | gaps 0.4 to 10.2 % |
| `experimental/contact-three-fingers` (b173b3c) | three fingers | pivot 0.5 %, grasp 0.3 % |
| `experimental/contact-flip-and-pick-up-box` (39d8762) | flip, and box over the edge | 0.35 % and 18 % |
| `experimental/contact-push-t-graph` (997730e) | Push-T on the graph | about 40 times faster, restricted graph |
| `deprecated/contact-per-edge-pairs-2d` (b04f574) | per-edge pairs | dropped |

The 3D graph of the line (786cf01): tip 63.70 / 65.23, two fingers 31.78 / 31.78, flip 95.85 /
113.28, corner 37.86 / 75.88 (L / U).

### Open questions for the user

1. Finger overlap in free motion (deferred).
2. States that are possible but never worth it: a modelling decision.
3. How to compare with the timings of Cheng et al.: their 2D median is 0.26 to 17 s and 3D 0.6 to
   46 s, as a feasibility-only RRT, while ours optimizes and gives a bound. Source:
   `scratchpad/cheng_tasks.md`.
4. Keep rounding with the object's states fixed always, or only when nothing rounds?
5. Rebase the snapshot branches onto daa4e9c now, or only when one is picked up?
6. Commit the PNG figures in `docs/notes/figures/` that the notes need?
