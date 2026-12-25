"""Offline SEKRET using IBM CPLEX. Compare directly with problems/offline.py."""
import numpy as np
from config import CONFIG
from problems.cplex_backend import cplex_model, configure_cplex, cplex_metadata, cplex_status
from problems.offline import scarq_schedule

_OFFLINE = CONFIG["offline"]


def offline_cplex(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
            *, syst, relax=_OFFLINE["relax"], Z=None,
            time_limit=_OFFLINE["time_limit_seconds"], mip_gap=_OFFLINE["mip_gap"],
            collect_solution=True, collect_service=False):
    """Global SEKRET. Z=None: MILP or Archive relaxation; supplied Z: fixed LP.

    Rates are bits/s, a is the net QKP change in bits, served keys are bits.
    Returns (solution, served, final stored, peak stored, solver metadata).
    With collect_solution=False and collect_service=True, only return r_h in solution.
    """
    T = list(syst.T)
    THETA = syst.THETA
    L, D = range(len(links)), range(len(demands))
    nodes = gss + haps
    fixed = Z is not None
    milp = not fixed and not relax
    relaxed = not fixed and relax
    if problem not in (1, 2) or not T or not L or not D or THETA <= 0 or T != list(range(len(T))):
        raise ValueError("Invalid SEKRET inputs or time grid.")
    if not np.isfinite([l.K_MAX[t] for l in links for t in T]).all() or any(l.K_MAX[t] < 0 for l in links for t in T):
        raise ValueError("Invalid link capacity.")
    if not np.isfinite([d.K_REQ[t] for d in demands for t in T]).all() or any(d.K_REQ[t] < 0 for d in demands for t in T):
        raise ValueError("Invalid demand rate.")
    if fixed:
        Z = np.asarray(Z)
        if Z.shape != (len(L), len(D), len(T)) or not np.isin(Z, (0, 1)).all():
            raise ValueError("Z must be a binary link × demand × time schedule.")
        for l in L:
            for d in D:
                for t in T:
                    if Z[l, d, t] and not (link_active[l][t] and demand_active[d][t]):
                        raise ValueError("Z activates an inactive link or demand.")
        for h in haps:
            if any(sum(Z[l, d, t] for l in L for d in D if links[l].n1 == h) > h.N_TX
                   or sum(Z[l, d, t] for l in L for d in D if links[l].n2 == h) > h.N_RX for t in T):
                raise ValueError("Z exceeds the HAP TX/RX limits.")

    with cplex_model("hap-qkd", threads=_OFFLINE["solver_threads"] if milp or problem == 1 else _OFFLINE["lp_threads"]) as m:
        configure_cplex(m, mip=milp or problem == 1, relaxed=relaxed,
                        time_limit=time_limit, mip_gap=mip_gap)

        # Decision variables: ordinary CPLEX variables, as in Archive.
        r_1, r_2, r_h, a, z, u, o = {}, {}, {}, {}, {}, {}, {}
        for l in L:
            for d in D:
                for t in T:
                    active = bool(link_active[l][t] and demand_active[d][t])
                    upper_bound = float(demands[d].K_REQ[t]) if active else 0.0
                    r_1[l, d, t] = m.continuous_var(lb=0, ub=upper_bound, name=f"r_1_{l}_{d}_{t}")
                    r_2[l, d, t] = m.continuous_var(lb=0, ub=upper_bound if f_qkp else 0, name=f"r_2_{l}_{d}_{t}")
                    if fixed:
                        z[l, d, t] = int(Z[l, d, t])
                    else:
                        z[l, d, t] = (m.binary_var(name=f"z_{l}_{d}_{t}") if milp else
                                      m.continuous_var(lb=0, ub=int(active), name=f"z_{l}_{d}_{t}"))
                        if milp:
                            z[l, d, t].ub = int(active)
        for d in D:
            for t in T:
                upper_bound = float(demands[d].K_REQ[t]) if demand_active[d][t] else 0.0
                r_h[d, t] = m.continuous_var(lb=0, ub=upper_bound, name=f"r_h_{d}_{t}")
        for l in L:
            for t in T:
                active = f_qkp and link_active[l][t]
                a[l, t] = m.continuous_var(lb=-m.infinity if active else 0,
                                   ub=float(links[l].K_MAX[t] * THETA) if active else 0, name=f"a_{l}_{t}")
        if problem == 1:
            for d in D:
                u[d] = m.binary_var(name=f"u_{d}")
        if milp:
            for n, node in enumerate(nodes):
                for d in D:
                    for t in T:
                        o[n, d, t] = m.continuous_var(lb=0, name=f"o_{n}_{d}_{t}")

        # Objective — same units and priorities as Archive.
        if problem == 1:
            m.set_multi_objective("max", [m.sum(u[d] for d in D),
                                  m.sum(r_h[d, t] for d in D for t in T)],
                                  priorities=[3, 2], abstols=[1e-2, 1e-2], reltols=[1e-2, 1e-2],
                                  names=["Primary", "Secondary"])
        else:
            m.maximize(THETA * m.sum(r_h[d, t] for d in D for t in T))

        # Maximum link capacity.
        m.add_constraints((m.sum(r_1[l, d, t] for d in D) <= links[l].K_MAX[t]
                      for l in L for t in T))

        # Maximum TX/RX connections. Fixed Z is checked above.
        if not fixed:
            m.add_constraints((m.sum(z[l, d, t] for l in L for d in D if links[l].n1 == haps[h]) <= haps[h].N_TX
                          for h in range(len(haps)) for t in T))
            m.add_constraints((m.sum(z[l, d, t] for l in L for d in D if links[l].n2 == haps[h]) <= haps[h].N_RX
                          for h in range(len(haps)) for t in T))

        # Flow conservation (source, destination, intermediate nodes).
        m.add_constraints((
            m.sum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n1 == demands[d].n1)
            - m.sum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n2 == demands[d].n1)
            == r_h[d, t] for d in D for t in T))
        m.add_constraints((
            m.sum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n2 == demands[d].n2)
            - m.sum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n1 == demands[d].n2)
            == r_h[d, t] for d in D for t in T))
        m.add_constraints((
            m.sum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n1 == nodes[n])
            - m.sum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n2 == nodes[n])
            == 0 for d in D for n in range(len(nodes))
            if nodes[n] != demands[d].n1 and nodes[n] != demands[d].n2 for t in T))

        # MTZ ordering (MILP only, exactly as in Archive).
        M = len(nodes)
        if milp:
            m.add_constraints((o[nodes.index(links[l].n2), d, t] >= o[nodes.index(links[l].n1), d, t]
                          + 1 - M * (1 - z[l, d, t])
                          for l in L for d in D for t in T))
            m.add_constraints((o[nodes.index(demands[d].n1), d, t] == 1 for d in D for t in T))
            m.add_constraints((o[nodes.index(demands[d].n2), d, t] == M for d in D for t in T))

        # The archived relaxation deliberately omits demand/link coordination.
        if not relaxed:
            m.add_constraints((r_h[d, t] >= r_1[l, d, t] + r_2[l, d, t]
                          for l in L for d in D for t in T))

        # Fresh keys can be used only if z is activated. Archive uses K_REQ*z.
        m.add_constraints((r_1[l, d, t] <= demands[d].K_REQ[t] * z[l, d, t]
                      for l in L for d in D for t in T))

        if problem == 1:
            m.add_constraints((m.sum(r_h[d, t] for t in T) >=
                          sum(demands[d].K_REQ[t] for t in T if demand_active[d][t]) * u[d]
                          for d in D))

        # QKP: the ORIGINAL cumulative-sum constraints, no extra QKP variables.
        # Preserve the Archive formulation even though a recursive form is algebraically equivalent.
        if f_qkp:
            m.add_constraints((r_2[l, d, 0] == 0 for l in L for d in D))
            m.add_constraints((m.sum(a[l, tp] for tp in range(t)) >=
                          THETA * m.sum(r_2[l, d, t] for d in D)
                          for l in L for t in T[1:]))
            m.add_constraints((a[l, t] == THETA * (
                          links[l].K_MAX[t] * m.sum(z[l, d, t] for d in D) -
                          m.sum(r_1[l, d, t] + r_2[l, d, t] for d in D))
                          for l in L for t in T))
            m.add_constraints((m.sum(a[l, tp] for tp in range(t + 1)) >= 0
                          for l in L for t in T))

        # Optional feasible incumbent from the existing SCAR-Q scheduler.
        # Use fresh keys ONLY for this start (no new optimization or QKP assumptions).
        # This is a CPLEX search hint, not a constraint or a replacement for a solve.
        if milp and _OFFLINE["mip_start"]:
            from docplex.mp.constants import WriteLevel
            incumbent = m.new_solution()
            start = scarq_schedule(haps, links, demands, syst, demand_active, link_active, f_qkp=False)
            for l in L:
                for d in D:
                    for t in T:
                        incumbent[z[l, d, t]] = int(start[l, d, t])
                        incumbent[r_1[l, d, t]] = float(demands[d].K_REQ[t] * int(start[l, d, t]))
                        incumbent[r_2[l, d, t]] = 0.0
                for t in T:
                    incumbent[a[l, t]] = float(THETA * sum(
                        (links[l].K_MAX[t] - demands[d].K_REQ[t]) * int(start[l, d, t]) for d in D)) if f_qkp else 0.0
            for d in D:
                for t in T:
                    incumbent[r_h[d, t]] = float(demands[d].K_REQ[t]) if start[:, d, t].any() else 0.0
                    for n, node in enumerate(nodes):
                        # A one-HAP path has increasing source (1), HAP (2), destination (M).
                        incumbent[o[n, d, t]] = M if node == demands[d].n2 else 2 if node in haps else 1
                if problem == 1:
                    incumbent[u[d]] = 0.0

            m.add_mip_start(incumbent, write_level=WriteLevel.AllVars, complete_vars=True)
        solved = m.solve(log_output=_OFFLINE["solver_log"])
        meta = cplex_metadata(m, solved, mip=milp or problem == 1, problem=problem)
        if solved is None:
            return None, None, None, None, meta
        served = float(THETA * sum(solved.get_value(v) for v in r_h.values()))
        storage = np.cumsum([sum(solved.get_value(a[l, t]) for l in L) for t in T])
        solution = None
        if collect_solution:
            solution = {name: {k: float(solved.get_value(v)) for k, v in variables.items()}
                        for name, variables in (("r_1", r_1), ("r_2", r_2), ("r_h", r_h), ("a", a), ("o", o), ("u", u))}
            solution["z"] = dict(z) if fixed else {k: float(solved.get_value(v)) for k, v in z.items()}
            solution.update(meta)
        elif collect_service:
            solution = {"r_h": {k: float(solved.get_value(v)) for k, v in r_h.items()}}
        return solution, served, float(storage[-1]), float(storage.max()), meta


def fixed_path_qkp_totals_cplex(capacities, requests, *, slot_seconds=1):
    """Figure 9, the two-link Archive LP, using explicit CPLEX variables.

    Input arrays are bits per slot, outputs are bits. Preserve the historical
    peak net addition metric as well as the actual peak cumulative inventory.
    """
    capacities = np.asarray(capacities, dtype=float)
    if capacities.ndim != 2 or capacities.shape[1] != 2 or slot_seconds <= 0:
        raise ValueError("Expected (slots, 2) generated-key amounts.")
    T = range(len(capacities))
    enabled = capacities.min(axis=1) > 0
    generated = capacities * enabled[:, None]
    with cplex_model("Fixed-path QKP") as m:
        r_1 = {(e, t): m.continuous_var(name=f"r_1_{e}_{t}") for e in range(2) for t in T}
        r_2 = {(e, t): m.continuous_var(name=f"r_2_{e}_{t}") for e in range(2) for t in T}
        r_h = {t: m.continuous_var(name=f"r_h_{t}") for t in T}
        a = {(e, t): m.continuous_var(lb=-m.infinity, name=f"a_{e}_{t}") for e in range(2) for t in T}
        qkp = {(e, t): m.continuous_var(name=f"qkp_{e}_{t}") for e in range(2) for t in T}
        m.add_constraints((r_1[e, t] <= float(generated[t, e] / slot_seconds) for e in range(2) for t in T))
        m.add_constraints((r_1[e, t] + r_2[e, t] == r_h[t] for e in range(2) for t in T))
        m.add_constraints((slot_seconds * r_2[e, t] <= (qkp[e, t-1] if t else 0) for e in range(2) for t in T))
        m.add_constraints((a[e, t] == float(generated[t, e]) - slot_seconds * (r_1[e, t] + r_2[e, t])
                      for e in range(2) for t in T))
        m.add_constraints((qkp[e, t] == (qkp[e, t-1] if t else 0) + a[e, t]
                      for e in range(2) for t in T))
        m.maximize(slot_seconds * m.sum(r_h[t] for t in T))
        cumulative = np.cumsum(generated, axis=0).min(axis=1)
        direct = generated.min(axis=1)
        for request in requests:
            requested = np.asarray(request, dtype=float)
            if requested.shape != (len(T),) or np.any(requested < 0) or not np.isfinite(requested).all():
                raise ValueError("Invalid demand profile for fixed-path QKP.")
            # This exact shortcut is retained from polished StratoQ: if every
            # prefix can satisfy demand, full service and net changes are known.
            if np.all(np.cumsum(requested) <= cumulative):
                served = requested.sum()
                changes = generated - requested[:, None]
            else:
                for t in T:
                    r_h[t].ub = float(requested[t] / slot_seconds)
                    for e in range(2):
                        r_1[e, t].ub = float(requested[t] / slot_seconds)
                        r_2[e, t].ub = float(requested[t] / slot_seconds)
                solution = m.solve(log_output=False, clean_before_solve=True)
                status = cplex_status(m, solution)
                if status != "optimal" or solution is None:
                    raise RuntimeError(f"Fixed-path QKP failed with CPLEX status {status}.")
                served = slot_seconds * sum(solution.get_value(r_h[t]) for t in T)
                changes = np.array([[solution.get_value(a[e, t]) for e in range(2)] for t in T])
            yield (float(requested.sum()), float(served), float(np.minimum(requested, direct).sum()),
                   float(changes.sum(axis=1).max()), float(np.cumsum(changes, axis=0).sum(axis=1).max()))
