"""Step 1: the relaxed solution (first moments) of the baseline against SNOPT's, on both sequences.

Saves SNOPT's feasible solutions (from the first moments and from noisy copies of them) for the
validity checks of later steps.

    PYTHONPATH=.:scripts/vertical_plane_manipulation:scripts/gap_study .venv/bin/python \
        scripts/gap_study/step1_compare.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np

from study import KNOWN_U, SEQUENCES, build, constraint_violations, snopt, solve_relaxation

NUM_NOISY_STARTS = 40
SEED = 0
LAYOUT = ["px", "pz", "cos", "sin", "x0", "x1", "f0", "f1"]


def main() -> None:
    out = Path("SCRIPT_OUTPUTS/gap_study/step1") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    print(f"Output folder: {out}")
    rng = np.random.default_rng(SEED)
    for sequence in SEQUENCES:
        program = build(sequence)
        relaxed = solve_relaxation(program, "pairs")
        print(f"\n== {sequence}: L={relaxed.cost:.4f} status={relaxed.status} mosek={relaxed.mosek_time:.3f}s row violation={relaxed.primal_violation:.1e}")
        feasible = []
        ok, cost, x = snopt(program, relaxed.x)
        print(f"SNOPT from first moments: success={ok} cost={cost:.4f}")
        if ok:
            feasible.append((cost, x))
        scale = np.maximum(np.abs(relaxed.x), 0.05)
        for _ in range(NUM_NOISY_STARTS):
            sigma = rng.choice([0.03, 0.1, 0.3])
            ok, cost, x = snopt(program, relaxed.x + sigma * scale * rng.standard_normal(len(relaxed.x)))
            if ok:
                feasible.append((cost, x))
        costs = sorted(c for c, _ in feasible)
        print(f"{len(feasible)} feasible SNOPT solutions, costs {np.round(costs[:5], 3)} ... {np.round(costs[-3:], 3)}")
        best_cost, best_x = min(feasible, key=lambda t: t[0])
        np.savez(out / f"{sequence}_snopt.npz", costs=np.array([c for c, _ in feasible]), xs=np.array([x for _, x in feasible]))
        np.save(out / f"{sequence}_relaxed_x.npy", relaxed.x)

        print("knot points (segment, k): relaxed | SNOPT best")
        best_knots = _knots(program, best_x)
        for i, (r, s) in enumerate(zip(relaxed.knot_points, best_knots)):
            print(f"  ({i // 3},{i % 3}) " + " ".join(f"{n}={a:+.3f}|{b:+.3f}" for n, a, b in zip(LAYOUT, r, s)))
        print("largest violations of the program at the first moments:")
        for violation, description in constraint_violations(program.prog, relaxed.x)[:12]:
            print(f"  {violation:.4f}  {description}")
        _print_spread(program, relaxed)
        print(f"known U {KNOWN_U[sequence]}, best here {best_cost:.4f}")


def _knots(program, x):
    index = {v.get_id(): i for i, v in enumerate(program.prog.decision_variables())}
    return [
        np.array([x[index[e.get_id()]] if hasattr(e, "get_id") else float(e) for e in knot]) for knot in program.entries
    ]


def _print_spread(program, relaxed) -> None:
    """Prints the standard deviation √(E[v²] − E[v]²) of the finger position and the pose at each
    knot point."""
    print("standard deviations of the relaxed solution (finger x, pose):")
    for s, (obj, xs, fs) in enumerate(program.segments):
        for k in range(3):
            items = []
            for name, v in [("x0", xs[0, k][0]), ("x1", xs[0, k][1]), ("pz", obj.poses[k][1]), ("cos", obj.poses[k][2]), ("sin", obj.poses[k][3])]:
                if hasattr(v, "get_id") and relaxed.moments.has(v, v):
                    mean = relaxed.result.GetSolution(v)
                    var = relaxed.moments.second_moment(relaxed.result, v, v) - mean**2
                    items.append(f"{name}={mean:+.3f}±{np.sqrt(max(var, 0)):.3f}")
            print(f"  ({s},{k}) " + " ".join(items))


if __name__ == "__main__":
    main()
