"""CPLEX setup and status mapping. All formulations live in separate files."""
import numpy as np
from config import CONFIG

OFFLINE = CONFIG["offline"]


def solver_name(solver):
    if solver not in ("gurobi", "cplex"):
        raise ValueError("solver must be 'gurobi' or 'cplex'.")
    return solver


def cplex_model(name, threads=1):
    try:
        import cplex
        from docplex.mp.model import Model
    except ImportError as exc:
        raise RuntimeError("Install both cplex and docplex in the notebook environment.") from exc
    model = Model(name=name)
    model.parameters.threads = threads
    return model


def configure_cplex(model, *, mip, relaxed=False, time_limit=None, mip_gap=None, planning=False):
    p = model.parameters
    if mip:
        p.timelimit = time_limit
        p.mip.tolerances.mipgap = mip_gap
        p.mip.tolerances.absmipgap = 1e-10  # Gurobi default absolute gap
        p.emphasis.mip = 0 if planning else OFFLINE["mip_focus"]
        # The two optimizers use different heuristic scales and cut controls.
        if not planning:
            if OFFLINE["heuristics"] == 0:
                p.mip.strategy.heuristiceffort = 0
            if OFFLINE["cuts"] == 0:
                p.mip.limits.cutsfactor = 1.0
        delay = CONFIG["planning"]["improve_start_seconds"] if planning else OFFLINE["improve_start_seconds"]
        if delay >= 0:
            p.mip.polishafter.time = delay
    else:
        if relaxed:
            methods = {-1: 0, 0: 1, 1: 2, 2: 4, 3: 6, 4: 6, 5: 6}
            p.lpmethod = methods[OFFLINE["lp_method"]]
            if OFFLINE["lp_presolve"] in (0, 1, 2):
                p.preprocessing.presolve = int(OFFLINE["lp_presolve"] != 0)
            if OFFLINE["lp_crossover"] == 0:
                p.solutiontype = 2  # nonbasic barrier solution (no crossover)
            elif OFFLINE["lp_crossover"] != -1:
                raise ValueError("CPLEX supports lp_crossover=-1 (auto) or 0 (disabled) in this project.")
        if OFFLINE["lp_time_limit_seconds"] > 0:
            p.timelimit = OFFLINE["lp_time_limit_seconds"]


def cplex_status(model, solution):
    details = model.solve_details
    code = details.status_code
    status = {
        1: "optimal", 101: "optimal", 102: "gap_limit", 301: "optimal",
        2: "unbounded", 3: "infeasible", 4: "infeasible_or_unbounded",
        5: "numerical_error", 6: "numerical_error", 10: "iteration_limit",
        11: "time_limit", 12: "objective_limit", 13: "interrupted",
        103: "infeasible", 107: "time_limit", 108: "time_limit",
        109: "numerical_error", 110: "numerical_error",
        113: "interrupted", 114: "interrupted", 115: "numerical_error",
        116: "numerical_error", 118: "unbounded", 119: "infeasible_or_unbounded",
    }.get(code, f"status_{code}")
    if code in (0, -1) or details.status is None:
        raise RuntimeError(f"CPLEX did not solve the model: {details}")
    if status in ("optimal", "gap_limit") and solution is None:
        raise RuntimeError(f"CPLEX reported {status} without a solution: {details}")
    return status


def cplex_metadata(model, solution, *, mip=False, problem=2):
    status = cplex_status(model, solution)
    details = model.solve_details
    gap = details.mip_relative_gap if problem == 2 and mip and solution is not None else None
    bound = (details.best_bound if mip else solution.objective_value if solution is not None and status == "optimal" else None) if problem == 2 else None
    if status == "optimal" and gap is not None and np.isfinite(gap) and gap > 1e-9:
        status = "gap_limit"
    return dict(status=status, mip_gap=float(gap) if gap is not None and np.isfinite(gap) else None,
                objective_bound=float(bound) if bound is not None and np.isfinite(bound) else None,
                solver_message=f"CPLEX status={details.status_code} ({details.status}), "
                               f"solutions={int(solution is not None)}, runtime={details.time:.1f}s, "
                               f"vars={model.number_of_variables}, constraints={model.number_of_constraints}")
