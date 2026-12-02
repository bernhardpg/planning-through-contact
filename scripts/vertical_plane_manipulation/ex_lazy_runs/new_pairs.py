def _pair_programs_by_segment(
    problem: VerticalPlaneProblem,
    object_vertices: list[list[ObjectState]],
    finger_vertices: list[list[FingerState]],
    num_segments: int,
    n: int,
    with_object_cost: bool,
    without_costs_of_contact_finger: bool,
    all_fingers_free: list[bool],
    initial_values: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    final_pose_values: npt.NDArray[np.float64],
    num_mosek_threads: int,
    cache: dict[tuple, StateProgram | None],
) -> list[dict[tuple[ObjectState, FingerState], StateProgram]]:
    """Returns, per segment, the program of _pair_program of each pair of an object vertex and a
    finger vertex of the segment that can occur together, with no cost if
    without_costs_of_contact_finger and the finger is in contact.

    A pair cannot occur when the object is flat on face i and the finger is on or beyond face i,
    where the table is, when face i is against the wall and the finger is on or beyond face i,
    where the wall is, or when MOSEK reports the pair's set infeasible.

    - In the first segment, initial_values fixes the object's pose and the finger's position at
      the first knot point.
    - In the last segment, final_pose_values fixes the object's pose at the last knot point.
    - When the linear equalities of every pair program of a segment fix the object's pose, or the
      finger's position, at the last knot point to one value, the next segment's pair programs
      fix it at their first knot point to that value. Every plan's states in a segment are
      vertices, so the plan's pair program is one of them.
    - In a segment where all_fingers_free is true, the pair programs fix F = 0 and τ = 0.

    cache holds the programs built so far, or None for an infeasible one, by their fixed values,
    settings and pair, and gets each new one.
    """
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    first_pose, first_finger_position = initial_values
    by_segment = []
    for segment in range(num_segments):
        last_pose = final_pose_values if segment == num_segments - 1 else None
        key = tuple(
            None if values is None else tuple(np.round(values, 9))
            for values in (first_pose, first_finger_position, last_pose)
        ) + (all_fingers_free[segment], with_object_cost, without_costs_of_contact_finger)
        pair_programs = {}
        for o in object_vertices[segment]:
            for f in finger_vertices[segment]:
                if f.face_idx in _faces_on_table_or_wall(o):
                    continue
                if key + (o, f) not in cache:
                    program = _pair_program(
                        problem,
                        o,
                        f,
                        n,
                        with_object_cost,
                        all_fingers_free[segment],
                        first_pose,
                        first_finger_position,
                        last_pose,
                    )
                    if without_costs_of_contact_finger and f.is_contact:
                        program = program._replace(costs=[])
                    is_feasible = not is_infeasible(program.convex_program, options)
                    cache[key + (o, f)] = program if is_feasible else None
                if cache[key + (o, f)] is not None:
                    pair_programs[(o, f)] = cache[key + (o, f)]
        by_segment.append(pair_programs)
        first_pose = _value_fixed_in_all(
            pair_programs.values(), lambda variables: variables.object_variables.poses[-1]
        )
        first_finger_position = _value_fixed_in_all(
            pair_programs.values(), lambda variables: variables.finger_variables.xs[-1]
        )
    return by_segment


def _value_fixed_in_all(
    state_programs: Iterable[StateProgram],
    entries_of: Callable[[_PairVariables], npt.NDArray[np.object_]],
) -> npt.NDArray[np.float64] | None:
    """Returns the value to which the linear equalities of every program fix its entries, or None
    if some program leaves them free or two fix them to different values."""
    values = [
        value_fixed_by_linear_equalities(p.convex_program, entries_of(p.variables))
        for p in state_programs
    ]
    fixed_values = [v for v in values if v is not None]
    if not values or len(fixed_values) < len(values):
        return None
    if not all(np.allclose(v, fixed_values[0], atol=1e-9) for v in fixed_values):
        return None
    return fixed_values[0]
