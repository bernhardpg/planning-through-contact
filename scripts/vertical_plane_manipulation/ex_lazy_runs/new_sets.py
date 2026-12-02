def _add_contact_face_sets(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    contact_face_programs: dict[Combination, StateProgram],
    left_out_combinations: list[Combination],
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> tuple[dict[Combination, VertexCopy], dict[ObjectState, _LeftOutCombinations]]:
    """Couples the object's and every finger's vertices of a segment through a set per
    combination of an object state and every finger's contact face, and a relaxation of the
    left-out combinations of each object state. Returns the copies of the sets, and the
    relaxations of the left-out combinations by object state.

    Let c = (c₀, …, c_{J−1}) give, per finger j, the face it touches, or None when it is free. Let
    P_oc be the set of (o, c) in contact_face_programs. A set is added only when the segment has a
    vertex of o and, for every finger j, a vertex with contact face cⱼ. The same holds for the
    combinations of left_out_combinations, whose relaxation _add_left_out_combinations adds per
    object state.

    - The combination has a weight y_oc ≥ 0 and a point z_oc ∈ y_oc P_oc.
    - The sum of y_oc over c, and the weight r_o of the left-out combinations of o, equals the flow
      into the object's vertex (segment, o). The object variables of the z_oc and of the left-out
      combinations' object point sum to the object's scaled variables summed over the copies on
      the incoming edges of (segment, o).
    - For each finger j and face i, the sum of y_oc over the combinations with cⱼ = i, and of the
      weights r_oji of the left-out combinations' points of finger j on face i, equals the flow
      into finger j's vertices of the segment in contact with face i, and the sum of the finger j
      variables of those points equals those vertices' scaled variables. The same weights with
      i = None sum to the flow into finger j's free vertices.
    - Each combination carries the costs of its program, in perspective form.

    Argument. In a plan, let (o, c) be the plan's object state and contact faces. If (o, c) is in
    contact_face_programs, its set is feasible by the argument of _contact_face_program, and the
    segment has the plan's vertices, so the combination is added. It gets weight 1 and the lift of
    the plan's point, and every other combination and relaxation gets weight 0 and point 0. If
    (o, c) is left out, the relaxation of o's left-out combinations takes the plan's point, by the
    argument of _add_left_out_combinations, and every combination gets weight 0. So each sum
    equals the plan's flows and variables, and the perspective costs at weight 1 are the plan's
    costs.
    """
    object_copies = incoming_copies_by_state(object_edges, segment)
    finger_copies = [incoming_copies_by_state(edges, segment) for edges in finger_graphs]

    def has_vertices(o: ObjectState, faces: tuple[int | None, ...]) -> bool:
        return o in object_copies and all(
            any(_contact_face(f) == face for f in copies)
            for face, copies in zip(faces, finger_copies)
        )

    sets = {
        (o, faces): add_pair(prog, segment, (o, faces), program)
        for (o, faces), program in contact_face_programs.items()
        if has_vertices(o, faces)
    }
    left_out_faces: dict[ObjectState, list[tuple[int | None, ...]]] = {}
    for o, faces in left_out_combinations:
        if has_vertices(o, faces):
            left_out_faces.setdefault(o, []).append(faces)
    left_out = {
        o: _add_left_out_combinations(prog, problem, segment, n, o, faces, first_pose, last_pose)
        for o, faces in left_out_faces.items()
    }
    for o, copies in object_copies.items():
        add_sum_equalities(
            prog,
            [s for (set_o, _), s in sets.items() if set_o == o]
            + ([left_out[o].object_copy] if o in left_out else []),
            lambda s: _object_entries(s.variables.object_variables),
            copies,
            lambda copy: _object_entries(copy.variables),
        )
    for j, copies_by_state in enumerate(finger_copies):
        for face in {_contact_face(f) for f in copies_by_state}:
            copies = [
                copy
                for f, state_copies in copies_by_state.items()
                if _contact_face(f) == face
                for copy in state_copies
            ]
            add_sum_equalities(
                prog,
                [s for (_, faces), s in sets.items() if faces[j] == face]
                + [l.finger_copies[j][face] for l in left_out.values() if face in l.finger_copies[j]],
                lambda s, j=j: (
                    [] if face is None else _finger_entries(s.variables.finger_variables[j])
                ),
                copies,
                lambda copy: [] if face is None else _finger_entries(copy.variables),
            )
    return sets, left_out


def _add_left_out_combinations(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    segment: int,
    n: int,
    o: ObjectState,
    left_out_faces: list[tuple[int | None, ...]],
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> _LeftOutCombinations:
    """Adds a relaxation of the combinations (o, c), c ∈ left_out_faces, of a segment, and returns
    its copies.

    Let O be the set of _object_program_of_combinations for o, and Gᵢ the set of
    _finger_program_in_contact for face i.

    - A weight r_o ≥ 0 and an object point in r_o O.
    - Per finger j and each contact face i that some c ∈ left_out_faces has as cⱼ, a weight
      r_oji ≥ 0, with Σᵢ r_oji = r_o, and, when i is a face, a point of finger j in r_oji Gᵢ.
    - At each knot point k = 0, …, n − 2, the object point's F equals the sum of the points' fⱼ
      over the fingers j and contact faces i, and the same holds for τ.
    - Each point carries its program's costs, in perspective form.

    Argument. In a plan with object state o and contact faces c ∈ left_out_faces, set r_o = 1 and
    r_ojcⱼ = 1, with the lifts of the plan's object variables and of each contact finger's
    variables as points, and every other weight and point to 0. The plan meets the object's
    constraints, the bounds on F and τ of _add_finger_force_and_torque_bounds, the fixed poses
    and the orientation, by the argument of _contact_face_program, so its lift is in O. Each
    contact finger meets its own constraints, so its lift is in G_cⱼ. The plan has F = Σⱼ fⱼ and
    τ = Σⱼ τⱼ over the fingers in contact, by the argument of _contact_face_program. The costs at
    weight 1 are the object's costs and the contact fingers' force costs at the plan's point.
    """
    num_fingers = problem.num_fingers
    object_copy = add_pair(
        prog,
        segment,
        (o, "left out"),
        _object_program_of_combinations(problem, o, n, first_pose, last_pose),
    )
    finger_copies: list[dict[int | None, VertexCopy]] = []
    for j in range(num_fingers):
        copies: dict[int | None, VertexCopy] = {}
        for face in sorted({faces[j] for faces in left_out_faces}, key=lambda f: -1 if f is None else f):
            if face is None:
                weight = prog.NewContinuousVariables(1, "r")[0]
                prog.AddBoundingBoxConstraint(0, np.inf, weight)
                empty = StateProgram(
                    _ContactFaceSetVariables(None, (None,) * num_fingers), MathematicalProgram(), []
                )
                copies[face] = VertexCopy(segment, (o, j, face), empty, np.array([]), weight)
            else:
                copies[face] = add_pair(
                    prog, segment, (o, j, face), _finger_program_in_contact(problem, face, j, n)
                )
        prog.AddLinearEqualityConstraint(
            sum(copy.flow for copy in copies.values()) - object_copy.flow == 0
        )
        finger_copies.append(copies)
    object_variables = object_copy.variables.object_variables
    contact_copies = [
        (j, copy) for j, copies in enumerate(finger_copies) for face, copy in copies.items() if face is not None
    ]
    for k in range(n - 1):
        for row in range(2):
            prog.AddLinearEqualityConstraint(
                object_copy.scaled(object_variables.finger_forces[k][row])
                - sum(copy.scaled(copy.variables.finger_variables[j].fs[k][row]) for j, copy in contact_copies)
                == 0
            )
        prog.AddLinearEqualityConstraint(
            object_copy.scaled(object_variables.finger_torques[k])
            - sum(copy.scaled(copy.variables.finger_variables[j].taus[k]) for j, copy in contact_copies)
            == 0
        )
    return _LeftOutCombinations(left_out_faces, object_copy, finger_copies)


def _object_program_of_combinations(
    problem: VerticalPlaneProblem,
    state: ObjectState,
    n: int,
    first_pose: npt.NDArray[np.float64] | None,
    last_pose: npt.NDArray[np.float64] | None,
) -> StateProgram:
    """Returns the equality coordinates relaxation of the object's program of _object_segment_program
    with the fixed poses and the orientation of _contact_face_program, with its costs removed and
    returned. Its variables are _ContactFaceSetVariables with every finger None."""
    prog, obj = _object_segment_program(problem, state, n)
    if first_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), first_pose, obj.poses[0])
    if last_pose is not None:
        prog.AddLinearEqualityConstraint(np.eye(4), last_pose, obj.poses[-1])
    add_orientation_of_faces_in_contact(prog, problem, state, obj.poses)
    return _relaxed_state_program(
        prog,
        _ContactFaceSetVariables(obj, (None,) * problem.num_fingers),
        _consecutive_knot_point_variables(lambda k: _object_entries(obj, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


def _finger_program_in_contact(
    problem: VerticalPlaneProblem, face: int, j: int, n: int
) -> StateProgram:
    """Returns the equality coordinates relaxation of finger j's program in contact with the face
    over a segment, of add_finger_segment_constraints, with its force cost removed and returned.
    Its variables are _ContactFaceSetVariables with only finger j's."""
    prog = MathematicalProgram()
    finger = add_finger_segment_constraints(prog, problem, FingerState(face, True), n)
    return _relaxed_state_program(
        prog,
        _ContactFaceSetVariables(
            None, tuple(finger if i == j else None for i in range(problem.num_fingers))
        ),
        _consecutive_knot_point_variables(lambda k: _finger_entries(finger, k), n),
        RelaxationMethod.EQUALITY_COORDINATES,
    )


_LEFT_OUT_WEIGHT_TOLERANCE = 1e-3


def _combinations_to_add(
    result: MathematicalProgramResult,
    left_out: list[dict[ObjectState, _LeftOutCombinations]],
    paths: list[tuple[list[VertexCopy], list[list[VertexCopy]]]],
) -> list[set[Combination]]:
    """Returns, per segment, the left-out combinations that the solution supports.

    - For each object state o whose left-out combinations have weight r_o above
      _LEFT_OUT_WEIGHT_TOLERANCE, the left-out combinations (o, c) whose weights r_ojcⱼ are above
      it for every finger j, or, if there is none, the one whose smallest r_ojcⱼ is largest.
    - The left-out combination of each sequence in paths in each segment.
    """
    to_add: list[set[Combination]] = [set() for _ in left_out]
    for segment, segment_left_out in enumerate(left_out):
        for o, relaxation in segment_left_out.items():
            if result.GetSolution(relaxation.object_copy.flow) <= _LEFT_OUT_WEIGHT_TOLERANCE:
                continue

            def smallest_weight(faces: tuple[int | None, ...]) -> float:
                return min(
                    result.GetSolution(copies[face].flow)
                    for copies, face in zip(relaxation.finger_copies, faces)
                )

            supported = {
                (o, faces)
                for faces in relaxation.faces
                if smallest_weight(faces) > _LEFT_OUT_WEIGHT_TOLERANCE
            }
            to_add[segment] |= supported or {(o, max(relaxation.faces, key=smallest_weight))}
    for object_path, finger_paths in paths:
        for segment, object_copy in enumerate(object_path):
            relaxation = left_out[segment].get(object_copy.state)
            faces = tuple(_contact_face(path[segment].state) for path in finger_paths)
            if relaxation is not None and faces in relaxation.faces:
                to_add[segment].add((object_copy.state, faces))
    return to_add


_PRUNING_MARGIN = 1e-3


def _vertices_with_bound_above(
    result: MathematicalProgramResult,
    prog: MathematicalProgram,
    object_edges: list[GraphEdge],
    finger_graphs: list[list[GraphEdge]],
    cost: float,
) -> set[tuple[int, int, Hashable]]:
    """Returns the vertices (g, segment, state), of the object's graph for g = 0 and of finger j's
    graph for g = 1 + j, whose lower bound L + minₑ rₑ, over the vertex's incoming edges e, exceeds
    cost by more than _PRUNING_MARGIN · max(1, |cost|). L is the relaxation's cost, and rₑ ≥ 0 is
    the dual of the bound φₑ ≥ 0, MOSEK's reduced cost of φₑ.

    Argument. Let (y, s) be an exact optimal dual solution of prog, with dual cost L. For every
    feasible point of prog, its cost minus L is the sum, over the constraints, of each dual times
    the constraint's slack, and each term is at least 0. One term is rₑ φₑ. A plan through the
    vertex is a feasible point with φₑ = 1 on one incoming edge e, so its cost is at least L + rₑ.
    MOSEK's dual meets its constraints and the duality gap only up to its tolerances, which the
    margin covers. Drake reports the reduced cost on each bound of φₑ, so rₑ is the largest of
    them, not their sum.
    """
    reduced_costs: dict[int, float] = {}
    for binding in prog.bounding_box_constraints():
        duals = result.GetDualSolution(binding)
        for variable, lower, dual in zip(
            binding.variables(), binding.evaluator().lower_bound(), duals
        ):
            if lower == 0:
                key = variable.get_id()
                reduced_costs[key] = max(reduced_costs.get(key, 0.0), dual)
    margin = _PRUNING_MARGIN * max(1.0, abs(cost))
    lower_bound = result.get_optimal_cost()
    above = set()
    for g, edges in enumerate([object_edges] + finger_graphs):
        incoming: dict[tuple[int, Hashable], list[float]] = {}
        for edge in edges:
            if edge.v is not None:
                incoming.setdefault((edge.v.segment, edge.v.state), []).append(
                    reduced_costs.get(edge.phi.get_id(), 0.0)
                )
        above |= {
            (g, segment, state)
            for (segment, state), costs in incoming.items()
            if lower_bound + min(costs) > cost + margin
        }
    return above
