PoseBox = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _reachable_object_vertices(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    num_segments: int,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
    num_mosek_threads: int,
) -> list[set[ObjectState]]:
    """Returns, per segment, the object states that a plan can be in, from boxes that hold the
    object's pose (x, z, cos θ, sin θ) at the first and the last knot point of each segment.

    Let Q_s(o) be the relaxation of _object_program_with_free_fingers for state o, with F = 0 and
    τ = 0 when every finger vertex on a path in segment s is free. For boxes A and B, let
    Q_s(o, A, B) be Q_s(o) with the first pose in A and the last pose in B.

    - Forward. A₀(o) is the initial pose, for each initial state o. In segment s, o is kept if
      Q_s(o, A_s(o), B) is feasible, where B is the target pose in the last segment and the
      workspace otherwise, and E_s(o) is the box of the smallest and the largest value of each
      entry of the last pose over it. A_{s+1}(o′) is the smallest box that holds E_s(o) for every
      kept o with o′ among its next states.
    - Backward. B_{T−1}(o) is the target pose, for each state o kept in the last segment. Going
      back from the last segment, o is kept if it was kept forward and Q_s(o, A_s(o), B_s(o)) is
      feasible, and S_s(o) is the box of the first pose over it. B_{s−1}(o′) is the smallest box
      that holds S_s(o) for every kept o among the next states of o′.

    Argument. Take a plan, with state oₛ in segment s. In segment s the plan meets the object's
    constraints, the bounds on F and τ, and the orientation, as in the argument of
    _contact_face_program. When every finger vertex of the segment is free, each finger has
    f = 0 and τ = 0, and the coupling of the graphs gives F = Σⱼ fⱼ and τ = Σⱼ τⱼ, so F = 0 and
    τ = 0. So the lift of the plan's point is in Q_s(oₛ). Its first pose in segment 0 is the
    initial pose, which is in A₀(o₀). If its first pose is in A_s(oₛ), its last pose is in
    E_s(oₛ). Consecutive segments share that pose, so it is the first pose of segment s + 1, in
    A_{s+1}(oₛ₊₁). By induction, the plan is in every Q_s(oₛ, A_s(oₛ), B), so oₛ is kept
    forward. The backward pass holds the same way from the target pose.
    """
    finger_vertices = [
        _finger_vertices_on_paths(problem, states, num_segments, j, lambda segment, state: True)
        for j in range(problem.num_fingers)
    ]
    fingers_free = [
        all(not state.is_contact for vertices in finger_vertices for state in vertices[segment])
        for segment in range(num_segments)
    ]
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    programs: dict[tuple[ObjectState, bool], StateProgram] = {}

    def pose_box(
        o: ObjectState, segment: int, first: PoseBox, last: PoseBox, k: int
    ) -> PoseBox | None:
        key = (o, fingers_free[segment])
        if key not in programs:
            programs[key] = _object_program_with_free_fingers(problem, o, n, fingers_free[segment])
        program = programs[key]
        prog, poses = program.convex_program, program.variables.poses
        boxes = [
            prog.AddBoundingBoxConstraint(*box, poses[i])
            for box, i in ((first, 0), (last, -1))
            if _is_variable_row(poses[i])
        ]
        bounds = []
        for entry in poses[k]:
            for sign in (1, -1):
                if not isinstance(entry, Variable):
                    bounds.append(sign * float(entry))
                    continue
                cost = prog.AddLinearCost(sign * entry)
                result = MosekSolver().Solve(prog, solver_options=options)
                prog.RemoveCost(cost)
                if not result.is_success():
                    for binding in boxes:
                        prog.RemoveConstraint(binding)
                    if result.get_solution_result() in (
                        SolutionResult.kInfeasibleConstraints,
                        SolutionResult.kInfeasibleOrUnbounded,
                    ):
                        return None
                    return _WHOLE_POSE_BOX
                bounds.append(sign * result.get_optimal_cost())
        for binding in boxes:
            prog.RemoveConstraint(binding)
        lower, upper = np.array(bounds[0::2]), np.array(bounds[1::2])
        return lower, upper

    def next_boxes(
        boxes: dict[ObjectState, PoseBox], follows: Callable[[ObjectState], list[ObjectState]]
    ) -> dict[ObjectState, PoseBox]:
        hulls: dict[ObjectState, PoseBox] = {}
        for o, (lower, upper) in boxes.items():
            for next_o in follows(o):
                if next_o in hulls:
                    lower_hull, upper_hull = hulls[next_o]
                    hulls[next_o] = (np.minimum(lower_hull, lower), np.maximum(upper_hull, upper))
                else:
                    hulls[next_o] = (lower, upper)
        return hulls

    def next_states(o: ObjectState) -> list[ObjectState]:
        return object_next_states(problem, o, allow_sliding)

    target_box = (target_pose_values, target_pose_values)
    first_boxes = [{o: (initial_pose_values, initial_pose_values) for o in states.object_initial_states}]
    kept_forward = []
    for segment in range(num_segments):
        last = target_box if segment == num_segments - 1 else _WHOLE_POSE_BOX
        last_boxes = {
            o: box
            for o, first in first_boxes[segment].items()
            if (box := pose_box(o, segment, first, last, -1)) is not None
        }
        if segment == num_segments - 1:
            last_boxes = {o: b for o, b in last_boxes.items() if o in states.object_final_states}
        kept_forward.append(set(last_boxes))
        first_boxes.append(next_boxes(last_boxes, next_states))
    kept = [set() for _ in range(num_segments)]
    last_boxes = {o: target_box for o in kept_forward[-1]}
    for segment in reversed(range(num_segments)):
        start_boxes = {
            o: box
            for o, last in last_boxes.items()
            if o in kept_forward[segment]
            and (box := pose_box(o, segment, first_boxes[segment][o], last, 0)) is not None
        }
        kept[segment] = set(start_boxes)
        if segment > 0:
            last_boxes = next_boxes(
                start_boxes,
                lambda o: [p for p in kept_forward[segment - 1] if o in next_states(p)],
            )
    return kept


_WHOLE_POSE_BOX = (np.array([-np.inf, -np.inf, -1.0, -1.0]), np.array([np.inf, np.inf, 1.0, 1.0]))


def _is_variable_row(entries: npt.NDArray[np.object_]) -> bool:
    return all(isinstance(e, Variable) for e in entries)


def _object_program_with_free_fingers(
    problem: VerticalPlaneProblem, state: ObjectState, n: int, fingers_free: bool
) -> StateProgram:
    """Returns the equality coordinates relaxation of the object's program of
    _object_segment_program with the orientation of add_orientation_of_faces_in_contact, and F = 0
    and τ = 0 at every knot point if fingers_free, without costs."""
    prog, obj = _object_segment_program(problem, state, n)
    if fingers_free:
        for k in range(n - 1):
            prog.AddLinearEqualityConstraint(np.eye(2), np.zeros(2), obj.finger_forces[k])
            prog.AddLinearEqualityConstraint(np.eye(1), np.zeros(1), [obj.finger_torques[k]])
    add_orientation_of_faces_in_contact(prog, problem, state, obj.poses)
    return _relaxed_state_program(
        prog,
        obj,
        _consecutive_knot_point_variables(lambda k: _object_entries(obj, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
    )
