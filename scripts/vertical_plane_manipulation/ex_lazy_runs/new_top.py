class RoundingCandidate(NamedTuple):
    """One sequence of states tried in rounding, and the outcome of rounding it.

    is_largest_flow says whether the sequence follows the largest flow in each graph, or was
    sampled from the flows. relaxed_knot_points are the first moments of the graph's relaxation on
    the sequence's vertices. restriction is the convex restriction to the sequence, and rounded is
    SNOPT from the restriction's first moments. The knot points list one entry per segment and
    knot point, ordered as knot_point_values.
    """

    is_largest_flow: bool
    object_states: list[ObjectState]
    finger_states: list[tuple[FingerState, ...]]
    relaxed_knot_points: list[npt.NDArray[np.float64]]
    restriction: RestrictionSolution
    rounded: SnoptSolution


class RoundResult(NamedTuple):
    """One solve of the graph's relaxation in plan, and the rounding of its sequences.

    num_vertices counts the vertices of the object's graph and of every finger's graph, and
    num_contact_face_sets the contact face sets. max_left_out_weight is the largest weight r_o of
    the relaxation of the left-out combinations of an object vertex, of _add_contact_face_sets, and
    0 when no combination is left out. best_rounded_cost is the lowest cost of a sequence that
    SNOPT rounds, in this round or an earlier one, or ∞. num_pruned_vertices counts the vertices
    that _vertices_with_bound_above drops after this round. peak_memory is the process's peak
    resident memory in bytes at the end of the round.
    """

    num_vertices: int
    num_contact_face_sets: int
    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    max_left_out_weight: float
    num_rounded: int
    num_candidates: int
    best_rounded_cost: float
    num_pruned_vertices: int
    peak_memory: int


class PlanResult(NamedTuple):
    """The outcome of the graph's relaxation in the last round, with MOSEK's own verdict and time,
    and of rounding each candidate sequence of states in every round.

    relaxed_cost is a lower bound on the cost of every plan through the graphs' states. Without
    pairs, the relaxation leaves out the finger-table constraints. graph_build_wall_time is the
    last round's, and includes the solves that check which sets are infeasible. candidates[0]
    follows the largest flow of the first round.
    """

    relaxed_cost: float
    relaxed_success: bool
    relaxed_mosek_time: float
    graph_build_wall_time: float
    candidates: list[RoundingCandidate]
    rounds: list[RoundResult]

    @property
    def best(self) -> RoundingCandidate:
        """Returns the candidate whose SNOPT solve succeeds at the lowest cost, or candidates[0]
        if none succeeds."""
        succeeded = [c for c in self.candidates if c.rounded.success]
        if not succeeded:
            return self.candidates[0]
        return min(succeeded, key=lambda c: c.rounded.cost)


class _PairVariables(NamedTuple):
    """The variables of a pair's program: the object's and the finger's over one segment."""

    object_variables: ObjectSegmentVariables
    finger_variables: FingerSegmentVariables


class _ContactFaceSetVariables(NamedTuple):
    """The variables of the program of an object state and every finger's contact face: the
    object's over one segment, or None, and, per finger, its variables if it is in contact or
    None."""

    object_variables: ObjectSegmentVariables | None
    finger_variables: tuple[FingerSegmentVariables | None, ...]


class _GraphStates(NamedTuple):
    """The states of the object's graph with its initial and final states, and, per finger, the
    states of its graph and its initial states."""

    object_states: list[ObjectState]
    object_initial_states: list[ObjectState]
    object_final_states: list[ObjectState]
    finger_states: list[tuple[list[FingerState], list[FingerState]]]


Combination = tuple[ObjectState, tuple[int | None, ...]]


class _LeftOutCombinations(NamedTuple):
    """The relaxation of the combinations of an object vertex left out of the program: the copy of
    the object's set with weight r_o, and per finger j a copy per contact face i with weight
    r_oji."""

    object_copy: VertexCopy
    finger_copies: list[dict[int | None, VertexCopy]]


def plan(
    problem: VerticalPlaneProblem,
    num_segments: int,
    n: int,
    initial_pose: PlanarPose,
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose: PlanarPose,
    allow_sliding: bool,
    relaxation_method: RelaxationMethod,
    pairwise_coupling: bool,
    contact_face_sets: bool,
    num_sampled_paths: int,
    num_mosek_threads: int,
    lazy_contact_face_sets: bool = False,
    prune_with_rounded_cost: bool = False,
    drop_unreachable_object_states: bool = False,
    max_num_rounds: int = 10,
) -> PlanResult:
    """Solves the relaxation, picks sequences of states from the flows, and rounds each, in one or
    more rounds.

    The object's table contacts can slide if allow_sliding, and only stick otherwise. Without
    pairwise_coupling, the object's vertex sets use relaxation_method. With it, each segment also
    has a set per pair of an object state and a finger state, made with the equality coordinates
    relaxation. With contact_face_sets, which needs pairwise_coupling, each segment also has a set
    per combination of an object state and every finger's contact face, or free, holding the
    object's program, the contact fingers' programs and F = Σⱼ fⱼ, τ = Σⱼ τⱼ, where F and τ are
    the object's summed finger force and torque and fⱼ and τⱼ finger j's.

    With lazy_contact_face_sets, the first round has no contact face set, and each later round
    adds those of _combinations_to_add for the previous round's solution. The combinations left out
    are relaxed as in _add_contact_face_sets, so every round's cost is a lower bound on the cost of
    every plan. The rounds stop when a round adds no combination. Then no left-out combination has
    weight above _LEFT_OUT_WEIGHT_TOLERANCE.

    With prune_with_rounded_cost, after each round in which MOSEK reports optimal and some
    sequence has rounded with cost U, the next round leaves out the vertices of
    _vertices_with_bound_above U. A plan through such a vertex costs more than U. So every round's
    cost, capped at U, is a lower bound on the cost of an optimal plan. The rounds stop when a
    round leaves out no new vertex and adds no combination, or after max_num_rounds.

    With drop_unreachable_object_states, the object's graph has only the vertices of
    _reachable_object_vertices.

    The sequences are a first one of largest flow or pair weight, and up to num_sampled_paths more,
    in each round. If pairwise_coupling, paths_from_pair_weights picks them from the pairs'
    weights. Otherwise, _paths_to_round picks them from each graph's flows. Rounding a sequence
    solves the convex restriction to its states with the equality coordinates relaxation, which
    holds the finger-table constraints. Rounding then runs SNOPT from the restriction's first
    moments.
    """
    if contact_face_sets and not pairwise_coupling:
        raise ValueError("contact_face_sets needs pairwise_coupling. Set pairwise_coupling=True.")
    if lazy_contact_face_sets and not contact_face_sets:
        raise ValueError("lazy_contact_face_sets needs contact_face_sets.")
    start = time.time()
    initial_pose_values, target_pose_values = _pose_values(initial_pose), _pose_values(target_pose)
    states = _graph_states(
        problem, n, initial_pose_values, initial_finger_positions, target_pose_values, allow_sliding
    )
    allowed_object_vertices = (
        _reachable_object_vertices(
            problem, states, num_segments, n, initial_pose_values, target_pose_values, allow_sliding
        )
        if drop_unreachable_object_states
        else [set(states.object_states) for _ in range(num_segments)]
    )
    if pairwise_coupling:
        pair_programs = _pair_programs_of_graphs(
            problem,
            states,
            allowed_object_vertices,
            num_segments,
            n,
            allow_sliding,
            contact_face_sets,
            initial_pose_values,
            initial_finger_positions,
            target_pose_values,
            num_mosek_threads,
        )
    else:
        pair_programs = None
    preparation_time = time.time() - start
    options = SolverOptions()
    options.SetOption(MosekSolver.id(), "MSK_IPAR_NUM_THREADS", num_mosek_threads)
    # MOSEK's presolve eliminator can return a solution of prog that MOSEK reports optimal but
    # that violates linear equality constraints by up to 1.2e-3.
    options.SetOption(MosekSolver.id(), "MSK_IPAR_PRESOLVE_ELIMINATOR_MAX_NUM_TRIES", 0)
    contact_face_programs: dict[tuple, StateProgram | None] = {}
    added_combinations: list[set[Combination]] | None = (
        [set() for _ in range(num_segments)] if lazy_contact_face_sets else None
    )
    removed_vertices: set[tuple[int, int, Hashable]] = set()
    transition_verdicts: dict[tuple, bool] = {}
    candidates: list[RoundingCandidate] = []
    rounds: list[RoundResult] = []
    for round_index in range(max_num_rounds):
        round_start = time.time()
        prog = MathematicalProgram()
        object_edges, finger_graphs, pairs, combinations, left_out = _add_graphs(
            prog,
            problem,
            states,
            allowed_object_vertices,
            pair_programs,
            num_segments,
            n,
            initial_pose_values,
            initial_finger_positions,
            target_pose_values,
            allow_sliding,
            relaxation_method,
            contact_face_sets,
            added_combinations,
            removed_vertices,
            contact_face_programs,
            transition_verdicts,
            num_mosek_threads,
        )
        _add_force_and_torque_coupling(prog, object_edges, finger_graphs, num_segments, n)
        build_wall_time = time.time() - round_start + (preparation_time if round_index == 0 else 0)
        result = MosekSolver().Solve(prog, solver_options=options)
        if pairwise_coupling:
            paths = paths_from_pair_weights(
                object_edges,
                finger_graphs,
                pairs,
                result,
                num_sampled_paths,
                follows_object_state=lambda pair, previous_object_state: True,
            )
        else:
            paths = _paths_to_round(object_edges, finger_graphs, result, num_sampled_paths)
        round_candidates = [
            _round_path(
                problem,
                result,
                object_path,
                finger_paths,
                i == 0,
                n,
                initial_pose,
                initial_finger_positions,
                target_pose,
                num_mosek_threads,
            )
            for i, (object_path, finger_paths) in enumerate(paths)
        ]
        candidates += round_candidates
        best_rounded_cost = min(
            (c.rounded.cost for c in candidates if c.rounded.success), default=np.inf
        )
        new_combinations = (
            _combinations_to_add(result, combinations, left_out, paths)
            if lazy_contact_face_sets
            else [set() for _ in range(num_segments)]
        )
        new_removed_vertices = (
            _vertices_with_bound_above(result, prog, object_edges, finger_graphs, best_rounded_cost)
            - removed_vertices
            if prune_with_rounded_cost and result.is_success() and np.isfinite(best_rounded_cost)
            else set()
        )
        rounds.append(
            RoundResult(
                num_vertices=len(
                    {(e.v.segment, e.v.state) for e in object_edges if e.v is not None}
                )
                + sum(
                    len({(e.v.segment, e.v.state) for e in edges if e.v is not None})
                    for edges in finger_graphs
                ),
                num_contact_face_sets=sum(len(c) for c in combinations),
                relaxed_cost=result.get_optimal_cost(),
                relaxed_success=result.is_success(),
                relaxed_mosek_time=result.get_solver_details().optimizer_time,
                graph_build_wall_time=build_wall_time,
                max_left_out_weight=max(
                    (
                        result.GetSolution(l.object_copy.flow)
                        for segment_left_out in left_out
                        for l in segment_left_out.values()
                    ),
                    default=0.0,
                ),
                num_rounded=sum(c.rounded.success for c in round_candidates),
                num_candidates=len(round_candidates),
                best_rounded_cost=best_rounded_cost,
                num_pruned_vertices=len(new_removed_vertices),
                peak_memory=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        if not any(new_combinations) and not new_removed_vertices:
            break
        if added_combinations is not None:
            for added, new in zip(added_combinations, new_combinations):
                added |= new
        removed_vertices |= new_removed_vertices
    last = rounds[-1]
    return PlanResult(
        relaxed_cost=last.relaxed_cost,
        relaxed_success=last.relaxed_success,
        relaxed_mosek_time=last.relaxed_mosek_time,
        graph_build_wall_time=last.graph_build_wall_time,
        candidates=candidates,
        rounds=rounds,
    )


def _graph_states(
    problem: VerticalPlaneProblem,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
) -> _GraphStates:
    """Returns the object's states of all_object_states, its initial and final states, which hold
    the initial and the target pose, and each finger's states and initial states."""
    object_states = all_object_states(problem, allow_sliding)
    return _GraphStates(
        object_states,
        _object_states_holding_pose(problem, object_states, n, 0, initial_pose_values),
        _object_states_holding_pose(problem, object_states, n, n - 1, target_pose_values),
        [
            _finger_graph_states_with_beyond_table_edge(problem, n, initial_finger_positions[j])
            for j in range(problem.num_fingers)
        ],
    )


def _object_vertices_on_paths(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    num_segments: int,
    allow_sliding: bool,
    is_vertex: Callable[[int, ObjectState], bool],
) -> list[list[ObjectState]]:
    return vertices_on_paths(
        states.object_states,
        num_segments,
        lambda state: object_next_states(problem, state, allow_sliding),
        states.object_initial_states,
        states.object_final_states,
        is_vertex,
    )


def _finger_vertices_on_paths(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    num_segments: int,
    j: int,
    is_vertex: Callable[[int, FingerState], bool],
) -> list[list[FingerState]]:
    finger_states, initial_states = states.finger_states[j]
    return vertices_on_paths(
        finger_states,
        num_segments,
        lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
        initial_states,
        finger_states,
        is_vertex,
    )


def _pair_programs_of_graphs(
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    allowed_object_vertices: list[set[ObjectState]],
    num_segments: int,
    n: int,
    allow_sliding: bool,
    contact_face_sets: bool,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    num_mosek_threads: int,
) -> list[list[dict[tuple[ObjectState, FingerState], StateProgram]]]:
    """Returns, per finger and segment, the pair programs of _pair_programs_by_segment for the
    allowed object vertices on paths and the finger's vertices on paths. With contact_face_sets,
    the pairs carry no object cost, and a pair whose finger is in contact carries no cost."""
    object_vertices = _object_vertices_on_paths(
        problem,
        states,
        num_segments,
        allow_sliding,
        lambda segment, state: state in allowed_object_vertices[segment],
    )
    finger_vertices = [
        _finger_vertices_on_paths(problem, states, num_segments, j, lambda segment, state: True)
        for j in range(problem.num_fingers)
    ]
    all_fingers_free = [
        all(not state.is_contact for vertices in finger_vertices for state in vertices[segment])
        for segment in range(num_segments)
    ]
    cache: dict[tuple, StateProgram | None] = {}
    return [
        _pair_programs_by_segment(
            problem,
            object_vertices,
            finger_vertices[j],
            num_segments,
            n,
            with_object_cost=j == 0 and not contact_face_sets,
            without_costs_of_contact_finger=contact_face_sets,
            all_fingers_free=all_fingers_free,
            initial_values=(initial_pose_values, initial_finger_positions[j]),
            final_pose_values=target_pose_values,
            num_mosek_threads=num_mosek_threads,
            cache=cache,
        )
        for j in range(problem.num_fingers)
    ]


def _add_graphs(
    prog: MathematicalProgram,
    problem: VerticalPlaneProblem,
    states: _GraphStates,
    allowed_object_vertices: list[set[ObjectState]],
    pair_programs: list[list[dict[tuple[ObjectState, FingerState], StateProgram]]] | None,
    num_segments: int,
    n: int,
    initial_pose_values: npt.NDArray[np.float64],
    initial_finger_positions: npt.NDArray[np.float64],
    target_pose_values: npt.NDArray[np.float64],
    allow_sliding: bool,
    relaxation_method: RelaxationMethod,
    contact_face_sets: bool,
    added_combinations: list[set[Combination]] | None,
    removed_vertices: set[tuple[int, int, Hashable]],
    contact_face_programs: dict[tuple, StateProgram | None],
    transition_verdicts: dict[tuple, bool],
    num_mosek_threads: int,
) -> tuple[
    list[GraphEdge],
    list[list[GraphEdge]],
    list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]],
    list[dict[Combination, VertexCopy]],
    list[dict[ObjectState, _LeftOutCombinations]],
]:
    """Adds the object's and each finger's graph to prog, without the vertices of
    removed_vertices, given as (0, segment, state) for the object and (1 + j, segment, state) for
    finger j. With pair programs, it adds the pairs, and, if contact_face_sets, the contact face
    sets of added_combinations, or of every combination when it is None. Without pairs, it adds the
    constraints of _exclude_fingers_beyond_the_face_on_the_table.

    Returns the object's edges, each finger's edges, each finger's pairs per segment, the contact
    face sets per segment, and the relaxations of the left-out combinations per segment. The last
    three are empty when not added.
    """

    def is_allowed(graph: int, segment: int, state: Hashable) -> bool:
        return (graph, segment, state) not in removed_vertices

    def object_vertices_on_paths(is_vertex: Callable[[int, ObjectState], bool]) -> list[list]:
        return _object_vertices_on_paths(
            problem,
            states,
            num_segments,
            allow_sliding,
            lambda segment, state: state in allowed_object_vertices[segment]
            and is_allowed(0, segment, state)
            and is_vertex(segment, state),
        )

    def finger_vertices_on_paths(
        j: int, is_vertex: Callable[[int, FingerState], bool]
    ) -> list[list]:
        return _finger_vertices_on_paths(
            problem,
            states,
            num_segments,
            j,
            lambda segment, state: is_allowed(1 + j, segment, state) and is_vertex(segment, state),
        )

    if pair_programs is not None:
        object_vertices, finger_vertices = vertices_with_pairs(
            object_vertices_on_paths, finger_vertices_on_paths, pair_programs
        )
    else:
        object_vertices = object_vertices_on_paths(lambda segment, state: True)
        finger_vertices = [
            finger_vertices_on_paths(j, lambda segment, state: True)
            for j in range(problem.num_fingers)
        ]
    object_edges = add_time_expanded_graph_relaxation(
        prog,
        states.object_states,
        num_segments,
        {
            state: (
                with_only_bounding_boxes(*_object_segment_program(problem, state, n))
                if pair_programs is not None
                else _object_state_program(problem, state, n, relaxation_method)
            )
            for state in states.object_states
        },
        lambda state: object_next_states(problem, state, allow_sliding),
        states.object_initial_states,
        states.object_final_states,
        lambda segment, state: state in object_vertices[segment],
        lambda variables: (variables.poses[0], variables.poses[-1]),
        initial_values=initial_pose_values,
        final_values=target_pose_values,
    )
    finger_graphs = [
        add_finger_graph_relaxation(
            prog,
            *states.finger_states[j],
            lambda state: _finger_next_states_with_beyond_table_edge(problem, state),
            num_segments,
            initial_finger_positions[j],
            (
                (lambda state: _finger_segment_bounds_program(problem, state, n))
                if pair_programs is not None
                else (lambda state: finger_segment_program(problem, state, n))
            ),
            lambda segment, state, j=j: state in finger_vertices[j][segment],
        )
        for j in range(problem.num_fingers)
    ]
    pairs: list[list[dict[tuple[ObjectState, FingerState], VertexCopy]]] = [
        [] for _ in finger_graphs
    ]
    combinations: list[dict[Combination, VertexCopy]] = []
    left_out: list[dict[ObjectState, _LeftOutCombinations]] = []
    if pair_programs is None:
        for segment in range(num_segments):
            for finger_edges in finger_graphs:
                _exclude_fingers_beyond_the_face_on_the_table(
                    prog, segment, object_edges, finger_edges
                )
        return object_edges, finger_graphs, pairs, combinations, left_out
    fingers_free = [
        all(not state.is_contact for vertices in finger_vertices for state in vertices[segment])
        for segment in range(num_segments)
    ]
    for segment in range(num_segments):
        for j, finger_edges in enumerate(finger_graphs):
            pairs[j].append(
                _add_pairwise_coupling(
                    prog, segment, object_edges, finger_edges, pair_programs[j][segment]
                )
            )
            if segment > 0:
                _add_transition_constraints(
                    prog,
                    problem,
                    segment,
                    n,
                    object_edges,
                    pairs[j][segment],
                    fingers_free=fingers_free[segment],
                    last_pose=target_pose_values if segment == num_segments - 1 else None,
                    num_mosek_threads=num_mosek_threads,
                    transition_verdicts=transition_verdicts,
                )
    if contact_face_sets:
        poses = _poses_fixed_by_pair_programs(pair_programs[0], initial_pose_values, target_pose_values)
        for segment in range(num_segments):
            candidates = _contact_face_combinations(
                object_vertices[segment],
                [vertices[segment] for vertices in finger_vertices],
                [programs[segment] for programs in pair_programs],
            )
            chosen = (
                candidates
                if added_combinations is None
                else [c for c in candidates if c in added_combinations[segment]]
            )
            programs = {
                combination: program
                for combination in chosen
                if (
                    program := _contact_face_program_from_cache(
                        problem, combination, n, *poses[segment], contact_face_programs, num_mosek_threads
                    )
                )
                is not None
            }
            left_out_combinations = [
                c
                for c in candidates
                if c not in chosen
                and contact_face_programs.get(_contact_face_program_key(c, *poses[segment]), 0)
                is not None
            ]
            segment_sets, segment_left_out = _add_contact_face_sets(
                prog,
                problem,
                segment,
                n,
                object_edges,
                finger_graphs,
                programs,
                left_out_combinations,
                *poses[segment],
            )
            combinations.append(segment_sets)
            left_out.append(segment_left_out)
    return object_edges, finger_graphs, pairs, combinations, left_out
