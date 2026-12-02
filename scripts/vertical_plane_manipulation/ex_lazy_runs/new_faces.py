def _contact_face(state: FingerState) -> int | None:
    """Returns the face the finger touches, or None when it is free."""
    return state.face_idx if state.is_contact else None


def _poses_fixed_by_pair_programs(
    pair_programs: list[dict[tuple[ObjectState, FingerState], StateProgram]],
    initial_pose_values: npt.NDArray[np.float64],
    final_pose_values: npt.NDArray[np.float64],
) -> list[tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]]:
    """Returns, per segment, the object's poses that the contact face programs fix at the first and
    the last knot point, or None.

    - In the first segment, initial_pose_values fixes the pose at the first knot point.
    - In the last segment, final_pose_values fixes the pose at the last knot point.
    - When the linear equalities of every pair program of one finger in a segment fix the object's
      pose at the last knot point to one value, the next segment fixes it at the first knot point
      to that value.
    """
    first_pose: npt.NDArray[np.float64] | None = initial_pose_values
    poses = []
    for segment, programs in enumerate(pair_programs):
        last_pose = final_pose_values if segment == len(pair_programs) - 1 else None
        poses.append((first_pose, last_pose))
        first_pose = _value_fixed_in_all(
            programs.values(), lambda variables: variables.object_variables.poses[-1]
        )
    return poses


def _contact_face_combinations(
    object_vertices: list[ObjectState],
    finger_vertices: list[list[FingerState]],
    pair_programs: list[dict[tuple[ObjectState, FingerState], StateProgram]],
) -> list[Combination]:
    """Returns the combinations (o, c) of a segment, with o an object vertex and c = (c₀, …, c_{J−1})
    the contact faces of fingers' vertices σ₀, …, σ_{J−1} of the segment such that each pair (o, σⱼ)
    has a program in pair_programs[j]. A plan's states in the segment are vertices and their
    pairs are feasible, so the plan's combination is one of them."""
    return [
        (o, faces)
        for o in object_vertices
        for faces in itertools.product(
            *[
                sorted(
                    {_contact_face(f) for f in vertices if (o, f) in programs},
                    key=lambda face: -1 if face is None else face,
                )
                for vertices, programs in zip(finger_vertices, pair_programs)
            ]
        )
    ]


def _contact_face_program_key(
    combination: Combination,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> tuple:
    return (combination,) + tuple(
        None if values is None else tuple(np.round(values, 9)) for values in (first_pose, last_pose)
    )


def _contact_face_program_from_cache(
    problem: VerticalPlaneProblem,
    combination: Combination,
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
    cache: dict[tuple, StateProgram | None],
    num_mosek_threads: int,
) -> StateProgram | None:
    """Returns the program of _contact_face_program for the combination, or None when MOSEK
    reports its set infeasible. cache holds the programs built so far, and gets each new one."""
    key = _contact_face_program_key(combination, first_pose, last_pose)
    if key not in cache:
        options = SolverOptions()
        options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
        program = _contact_face_program(problem, *combination, n, first_pose, last_pose)
        cache[key] = None if is_infeasible(program.convex_program, options) else program
    return cache[key]
