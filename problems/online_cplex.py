"""One-slot SEKRET LP, separate CPLEX formulation."""
import numpy as np
from problems.cplex_backend import cplex_model, cplex_status
from problems.solver_status import OnlineSolveFailure


def online_sekret_cplex(scenario, time, choice, requested, stored, *, time_limit=None):
    """One-slot SEKRET LP, Archive's named r_1, r_2, r_h, a variables.

    The masked HAP choices fix Z; no extra path restriction is imposed on
    stored keys. All inputs/output are in bits/s except QKP inventory (bits).
    """
    E, D, N = range(len(stored)), range(len(requested)), range(scenario.node_count)
    theta = scenario.slot_seconds
    active = scenario.link_active[time]
    K_MAX = scenario.capacity[time]
    K_REQ = np.asarray(requested, dtype=float)
    Z = np.zeros((len(E), len(D)), dtype=int)
    for h, pick in enumerate(choice):
        if pick:
            d = pick - 1
            if not scenario.path_active[time, h, d] or K_REQ[d] <= 0:
                raise ValueError("The policy selected an inactive path or demand.")
            Z[scenario.paths[h, d], d] = 1
    if np.any(Z.sum(axis=1) > 1):
        raise ValueError("Multiple activations of a physical link.")
    if not np.isfinite(K_REQ).all() or np.any(K_REQ < 0) or not np.isfinite(stored).all() or np.any(stored < 0):
        raise ValueError("Invalid online demand or QKP inventory.")

    # No fresh or stored keys can be used on unavailable links. As in Archive,
    # the existing QKP inventory survives an unavailable slot.
    with cplex_model("Online-SEKRET") as m:
        if time_limit is not None:
            m.parameters.timelimit = time_limit
        r_1 = {(e, d): m.continuous_var(ub=float(K_REQ[d]) * int(Z[e, d]), name=f"r_1_{e}_{d}")
               for e in E for d in D}
        r_2 = {(e, d): m.continuous_var(ub=float(K_REQ[d]) if active[e] else 0., name=f"r_2_{e}_{d}")
               for e in E for d in D}
        r_h = {d: m.continuous_var(ub=float(K_REQ[d]), name=f"r_h_{d}") for d in D}
        a = {e: m.continuous_var(lb=-float(stored[e]) if active[e] else 0.,
                                ub=float(K_MAX[e] * theta), name=f"a_{e}") for e in E}
        m.maximize(theta * m.sum(r_h[d] for d in D))

        # (5) Flow conservation.
        m.add_constraints((
            m.sum(r_1[e, d] + r_2[e, d] for e in scenario.outgoing[n])
            - m.sum(r_1[e, d] + r_2[e, d] for e in scenario.incoming[n])
            == (r_h[d] if n == scenario.demand_src[d] else -r_h[d] if n == scenario.demand_dst[d] else 0)
            for d in D for n in N))
        # (8) already enforced by one masked path per HAP.
        # (10)-(12) Link capacity and served-rate coordination.
        m.add_constraints((m.sum(r_1[e, d] for d in D) <= float(K_MAX[e]) for e in E))
        m.add_constraints((r_h[d] >= r_1[e, d] + r_2[e, d] for e in E for d in D))
        # (9) Prior QKP only; carry forward unused generated and stored keys.
        m.add_constraints((theta * m.sum(r_2[e, d] for d in D) <= float(stored[e])
                      for e in E))
        m.add_constraints((a[e] == theta * (
            float(K_MAX[e]) * int(Z[e].sum()) - m.sum(r_1[e, d] + r_2[e, d] for d in D))
            for e in E))
        solution = m.solve(log_output=False)
        status = cplex_status(m, solution)
        if status != "optimal" or solution is None:
            if status == "interrupted":
                raise InterruptedError("Online-SEKRET interrupted.")
            raise OnlineSolveFailure(status, f"Online-SEKRET slot {time+1}: CPLEX status={m.solve_details.status_code} ({status}), runtime={m.solve_details.time:.1f}s.")
        served = np.array([solution.get_value(r_h[d]) for d in D])
        next_storage = np.asarray(stored) + np.array([solution.get_value(a[e]) for e in E])
        if np.any(next_storage < -1e-5):
            raise RuntimeError("Online-SEKRET returned negative QKP inventory.")
        return served, np.maximum(next_storage, 0.0)

