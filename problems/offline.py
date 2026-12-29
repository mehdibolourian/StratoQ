"""Offline SEKRET and SCAR-Q/MCR-Q (Archive-style Gurobi formulation)."""
from collections import Counter, defaultdict

import numpy as np

from config import CONFIG, sweep
from problems.gurobi import gurobi_api, gurobi_model, gurobi_status

_OFFLINE = CONFIG["offline"]
FIGURE_11_DEMANDS = sweep("evaluation_sweep")
OFFLINE_LABELS = {"optimal": "SEKRET MILP", "relaxed": "Relaxed SEKRET (Archive)",
                  "scarq": "SCAR-Q", "mcrq": "MCR-Q"}


def offline(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
            *, syst, relax=_OFFLINE["relax"], Z=None,
            time_limit=_OFFLINE["time_limit_seconds"], mip_gap=_OFFLINE["mip_gap"],
            collect_solution=True, collect_service=False, solver=CONFIG["offline"]["solver"]):
    """Global SEKRET. Z=None: MILP or Archive relaxation; supplied Z: fixed LP.

    Rates are bits/s, a is the net QKP change in bits, served keys are bits.
    Returns (solution, served, final stored, peak stored, solver metadata).
    With collect_solution=False and collect_service=True, only return r_h in solution.
    """
    if solver == "cplex":
        from problems.offline_cplex import offline_cplex
        return offline_cplex(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
                             syst=syst, relax=relax, Z=Z, time_limit=time_limit, mip_gap=mip_gap,
                             collect_solution=collect_solution, collect_service=collect_service)
    if solver != "gurobi":
        raise ValueError("solver must be 'gurobi' or 'cplex'.")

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

    gp = gurobi_api()
    GRB = gp.GRB
    # Only the SCAR-Q and MCR-Q reward traces use the compact fixed-schedule LP.
    reference = (fixed and f_qkp and problem == 2 and collect_service and not collect_solution
                 and np.all(Z.sum(axis=1) <= 1))
    if reference:
        # A link cannot supply stored keys before its first positive generation.
        generation = np.asarray([edge.K_MAX for edge in links], dtype=float) * Z.sum(axis=1)
        prior = np.zeros_like(generation, dtype=bool)
        prior[:, 1:] = np.maximum.accumulate(generation[:, :-1] > 0, axis=1)

    with gurobi_model(gp, "hap-qkd", threads=_OFFLINE["solver_threads"] if milp or problem == 1 else _OFFLINE["lp_threads"]) as m:
        m.Params.OutputFlag = int(_OFFLINE["solver_log"])

        if milp or problem == 1:
            m.Params.TimeLimit = time_limit
            m.Params.MIPGap = mip_gap
            m.Params.MIPFocus = _OFFLINE["mip_focus"]
            m.Params.Heuristics = _OFFLINE["heuristics"]
            m.Params.Cuts = _OFFLINE["cuts"]
            m.Params.ImproveStartTime = _OFFLINE["improve_start_seconds"]
        else:
            if reference:
                m.Params.Method = 1  # Dual simplex
            elif relaxed:
                m.Params.Method = _OFFLINE["lp_method"]
                m.Params.Presolve = _OFFLINE["lp_presolve"]
                m.Params.Crossover = _OFFLINE["lp_crossover"]

            if _OFFLINE["lp_time_limit_seconds"] > 0:
                m.Params.TimeLimit = _OFFLINE["lp_time_limit_seconds"]

        # Decision variables
        r_1, r_2, r_h, a, z, u, o = {}, {}, {}, {}, {}, {}, {}
        inventory = {}
        for l in L:
            for d in D:
                for t in T:
                    active = bool(link_active[l][t] and demand_active[d][t])
                    upper_bound = float(demands[d].K_REQ[t]) if active else 0.0
                    fresh = not reference or (upper_bound > 0 and Z[l, d, t] and generation[l, t] > 0)
                    stored = not reference or (upper_bound > 0 and prior[l, t])
                    r_1[l, d, t] = m.addVar(lb=0, ub=upper_bound, name=f"r_1_{l}_{d}_{t}") if fresh else 0
                    r_2[l, d, t] = m.addVar(lb=0, ub=upper_bound if f_qkp else 0, name=f"r_2_{l}_{d}_{t}") if stored else 0
                    if fixed:
                        z[l, d, t] = int(Z[l, d, t])
                    else:
                        z[l, d, t] = m.addVar(lb=0, ub=int(active), vtype=GRB.BINARY if milp else GRB.CONTINUOUS,
                                               name=f"z_{l}_{d}_{t}")
        for d in D:
            for t in T:
                upper_bound = float(demands[d].K_REQ[t]) if demand_active[d][t] else 0.0
                r_h[d, t] = m.addVar(lb=0, ub=upper_bound, name=f"r_h_{d}_{t}")
        for l in L:
            for t in T:
                if reference:
                    inventory[l, t] = m.addVar(lb=0, name=f"qkp_over_theta_{l}_{t}")
                    continue
                active = f_qkp and link_active[l][t]
                a[l, t] = m.addVar(lb=-GRB.INFINITY if active else 0,
                                   ub=float(links[l].K_MAX[t] * THETA) if active else 0, name=f"a_{l}_{t}")
        if problem == 1:
            for d in D:
                u[d] = m.addVar(vtype=GRB.BINARY, name=f"u_{d}")
        if milp:
            for n, node in enumerate(nodes):
                for d in D:
                    for t in T:
                        o[n, d, t] = m.addVar(lb=0, name=f"o_{n}_{d}_{t}")

        # Objective
        if problem == 1:
            m.ModelSense = GRB.MAXIMIZE
            m.setObjectiveN(gp.quicksum(u[d] for d in D), index=0, priority=3,
                            abstol=1e-2, reltol=1e-2, name="Primary")
            m.setObjectiveN(gp.quicksum(r_h[d, t] for d in D for t in T), index=1,
                            priority=2, abstol=1e-2, reltol=1e-2, name="Secondary")
        else:
            m.setObjective(THETA * gp.quicksum(r_h[d, t] for d in D for t in T), GRB.MAXIMIZE)

        # Maximum link capacity.
        m.addConstrs((gp.quicksum(r_1[l, d, t] for d in D) <= links[l].K_MAX[t]
                      for l in L for t in T), name="max_link_capacity")

        # Maximum TX/RX connections. Fixed Z is checked above.
        if not fixed:
            m.addConstrs((gp.quicksum(z[l, d, t] for l in L for d in D if links[l].n1 == haps[h]) <= haps[h].N_TX
                          for h in range(len(haps)) for t in T), name="max_tx_connections")
            m.addConstrs((gp.quicksum(z[l, d, t] for l in L for d in D if links[l].n2 == haps[h]) <= haps[h].N_RX
                          for h in range(len(haps)) for t in T), name="max_rx_connections")

        # Flow conservation (source, destination, intermediate nodes).
        m.addConstrs((
            gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n1 == demands[d].n1)
            - gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n2 == demands[d].n1)
            == r_h[d, t] for d in D for t in T), name="flow_conservation_1")
        m.addConstrs((
            gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n2 == demands[d].n2)
            - gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n1 == demands[d].n2)
            == r_h[d, t] for d in D for t in T), name="flow_conservation_2")
        m.addConstrs((
            gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n1 == nodes[n])
            - gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for l in L if links[l].n2 == nodes[n])
            == 0 for d in D for n in range(len(nodes))
            if nodes[n] != demands[d].n1 and nodes[n] != demands[d].n2 for t in T), name="flow_conservation_3")

        # MTZ ordering (MILP only)
        M = len(nodes)
        if milp:
            m.addConstrs((o[nodes.index(links[l].n2), d, t] >= o[nodes.index(links[l].n1), d, t]
                          + 1 - M * (1 - z[l, d, t])
                          for l in L for d in D for t in T), name="ordering_constraint_1")
            m.addConstrs((o[nodes.index(demands[d].n1), d, t] == 1 for d in D for t in T), name="source_order")
            m.addConstrs((o[nodes.index(demands[d].n2), d, t] == M for d in D for t in T), name="destination_order")

        # The relaxation omits demand/link coordination.
        if not relaxed:
            m.addConstrs((r_h[d, t] >= r_1[l, d, t] + r_2[l, d, t]
                          for l in L for d in D for t in T
                          if not reference or (demand_active[d][t] and link_active[l][t]
                                               and (Z[l, d, t] or prior[l, t]))),
                         name="demand_link_coordination")

        # In the reference LP the fresh-key bounds already enforce Z.
        if not reference:
            m.addConstrs((r_1[l, d, t] <= demands[d].K_REQ[t] * z[l, d, t]
                          for l in L for d in D for t in T), name="key_rate_routing_coordination")

        if problem == 1:
            m.addConstrs((gp.quicksum(r_h[d, t] for t in T) >=
                          sum(demands[d].K_REQ[t] for t in T if demand_active[d][t]) * u[d]
                          for d in D), name="satisfaction_lower")

        if reference:
            # End-of-slot QKP divided by THETA. Only earlier keys can supply r_2.
            m.addConstrs((gp.quicksum(r_2[l, d, t] for d in D) <= inventory[l, t - 1]
                          for l in L for t in T[1:] if prior[l, t]), name="qkp_min_capacity")
            m.addConstrs((inventory[l, t] == inventory.get((l, t - 1), 0) + float(generation[l, t])
                          - gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for d in D)
                          for l in L for t in T), name="qkp_sequence")
        elif f_qkp:
            m.addConstrs((r_2[l, d, 0] == 0 for l in L for d in D), name="initial_empty_QKP")
            m.addConstrs((gp.quicksum(a[l, tp] for tp in range(t)) >=
                          THETA * gp.quicksum(r_2[l, d, t] for d in D)
                          for l in L for t in T[1:]), name="qkp_min_capacity")
            m.addConstrs((a[l, t] == THETA * (
                          links[l].K_MAX[t] * gp.quicksum(z[l, d, t] for d in D) -
                          gp.quicksum(r_1[l, d, t] + r_2[l, d, t] for d in D))
                          for l in L for t in T), name="qkp_sequence")
            m.addConstrs((gp.quicksum(a[l, tp] for tp in range(t + 1)) >= 0
                          for l in L for t in T), name="positive_storage")

        # Optional feasible incumbent from the existing SCAR-Q scheduler.
        # Initialize the MILP with fresh keys only.
        # This is a Gurobi search hint, not a constraint or a replacement for a solve.
        m.update()
        if milp and _OFFLINE["mip_start"]:
            start = scarq_schedule(haps, links, demands, syst, demand_active, link_active, f_qkp=False)
            for l in L:
                for d in D:
                    for t in T:
                        z[l, d, t].Start = int(start[l, d, t])
                        r_1[l, d, t].Start = float(demands[d].K_REQ[t] * int(start[l, d, t]))
                        r_2[l, d, t].Start = 0.0
                for t in T:
                    a[l, t].Start = float(THETA * sum(
                        (links[l].K_MAX[t] - demands[d].K_REQ[t]) * int(start[l, d, t]) for d in D)) if f_qkp else 0.0
            for d in D:
                for t in T:
                    r_h[d, t].Start = float(demands[d].K_REQ[t]) if start[:, d, t].any() else 0.0
                    for n, node in enumerate(nodes):
                        # A one-HAP path has increasing source (1), HAP (2), destination (M).
                        o[n, d, t].Start = M if node == demands[d].n2 else 2 if node in haps else 1
                if problem == 1:
                    u[d].Start = 0.0

        m.update()
        if _OFFLINE["solver_log"]:
            m.printStats()
        m.optimize()
        status = gurobi_status(GRB, m.Status)
        gap = m.MIPGap if problem == 2 and m.IsMIP and m.SolCount else None
        bound = None
        if problem == 2:
            try:
                bound = m.ObjBound if m.IsMIP else m.ObjVal if status == "optimal" else None
            except (AttributeError, gp.GurobiError):
                pass  # E.g., time limit before a root bound was available.
        if status == "optimal" and gap is not None and gap > 1e-9:
            status = "gap_limit"
        meta = {"status": status, "mip_gap": float(gap) if gap is not None and np.isfinite(gap) else None,
                "objective_bound": float(bound) if bound is not None and np.isfinite(bound) else None,
                "solver_message": f"Gurobi status={m.Status}, solutions={m.SolCount}, "
                                  f"runtime={m.Runtime:.1f}s, vars={m.NumVars}, constraints={m.NumConstrs}"}
        if not m.SolCount:
            return None, None, None, None, meta
        served = float(THETA * sum(v.X for v in r_h.values()))
        if reference:
            storage = np.array([THETA * sum(inventory[l, t].X for l in L) for t in T])
        else:
            storage = np.cumsum([sum(a[l, t].X for l in L) for t in T])
        solution = None
        if collect_solution:
            solution = {name: {k: float(v.X) for k, v in variables.items()}
                        for name, variables in (("r_1", r_1), ("r_2", r_2), ("r_h", r_h), ("a", a), ("o", o), ("u", u))}
            solution["z"] = dict(z) if fixed else {k: float(v.X) for k, v in z.items()}
            solution.update(meta)
        elif collect_service:
            solution = {"r_h": {k: float(v.X) for k, v in r_h.items()}}
        return solution, served, float(storage[-1]), float(storage.max()), meta


def one_hap_paths(haps, links, demands):
    outgoing = defaultdict(list)
    hap_index = {hap: i for i, hap in enumerate(haps)}
    for i, edge in enumerate(links):
        outgoing[edge.n1].append((i, edge.n2))
    # Link order breaks contention ties.
    return [[(up, down, hap_index[hap])
             for up, hap in outgoing[d.n1] if hap in hap_index
             for down, dst in outgoing[hap] if dst == d.n2]
            for d in demands]


def scarq_schedule(haps, links, demands, syst, demand_active, link_active, *, f_qkp=True):
    """Build the archived SCAR-Q activation schedule for the fixed SEKRET LP."""
    paths = one_hap_paths(haps, links, demands)
    capacity = np.asarray([edge.K_MAX for edge in links])
    requests = np.asarray([d.K_REQ for d in demands])
    active_demands = np.asarray(demand_active[:len(demands)], dtype=bool)
    z = np.zeros((len(links), len(demands), requests.shape[1]), dtype=np.uint8)
    qkp = np.zeros(len(links))

    for t in syst.T:
        # Lines 3–5: feasibility, scarcity ordering and contention.
        active = np.flatnonzero(active_demands[:, t])
        fresh, required = capacity[:, t], requests[:, t]
        needed_keys = required * syst.THETA
        feasible = {
            d: [(up, down, h) for up, down, h in paths[d]
                if link_active[up, t] and link_active[down, t]
                and ((fresh[up] >= required[d] and fresh[down] >= required[d])
                     or (f_qkp and qkp[up] >= needed_keys[d] and qkp[down] >= needed_keys[d]))]
            for d in active
        }
        order = sorted(active, key=lambda d: (len(feasible[d]), -required[d]))
        contention = Counter(e for options in feasible.values() for up, down, _ in options for e in (up, down))
        connected = set()

        # Try the next path in contention order if the HAP is already connected.
        for d in order:
            available = (path for path in feasible[d] if path[2] not in connected)
            path = min(available, key=lambda p: contention[p[0]] + contention[p[1]], default=None)
            if path is None:
                continue
            up, down, hap = path
            if f_qkp and qkp[up] >= needed_keys[d] and qkp[down] >= needed_keys[d]:
                qkp[[up, down]] -= needed_keys[d]
                continue
            z[[up, down], d, t] = 1
            connected.add(hap)
            if f_qkp:
                qkp[[up, down]] += np.maximum(0, (fresh[[up, down]] - required[d]) * syst.THETA)
    return z


def mcrq_schedule(haps, links, demands, syst, demand_active, link_active, *, rng):
    """Build z in Algorithm 3 by sampling among feasible 1-HAP paths."""
    paths = one_hap_paths(haps, links, demands)
    capacity = np.asarray([edge.K_MAX for edge in links])
    requests = np.asarray([d.K_REQ for d in demands])
    active_demands = np.asarray(demand_active[:len(demands)], dtype=bool)
    z = np.zeros((len(links), len(demands), requests.shape[1]), dtype=np.uint8)
    usable = np.asarray(link_active[:len(links)], dtype=bool) & (capacity > 0)
    for t in syst.T:
        active = np.flatnonzero(active_demands[:, t]).tolist()
        connected = set()
        for d in rng.sample(active, len(active)):
            feasible = [(up, down, h) for up, down, h in paths[d]
                        if h not in connected and usable[up, t] and usable[down, t]]
            if feasible:
                up, down, hap = rng.choice(feasible)
                z[[up, down], d, t] = 1
                connected.add(hap)
    return z


def offline_scarq_policy(gss, haps, links, demands, syst, demand_active, link_active, *, f_qkp=True, **options):
    """Algorithm 2: construct the schedule, then solve one global fixed-Z LP."""
    Z = scarq_schedule(haps, links, demands, syst, demand_active, link_active, f_qkp=f_qkp)
    return offline(gss, haps, links, demands, f_qkp, 2, demand_active, link_active,
                   syst=syst, Z=Z, **options)


def offline_mcrq_policy(gss, haps, links, demands, syst, demand_active, link_active, *, rng, f_qkp=True, **options):
    """Algorithm 3: one random schedule and its global fixed-Z LP."""
    Z = mcrq_schedule(haps, links, demands, syst, demand_active, link_active, rng=rng)
    return offline(gss, haps, links, demands, f_qkp, 2, demand_active, link_active,
                   syst=syst, Z=Z, **options)


def fixed_path_qkp_totals(capacities, requests, *, slot_seconds=1, solver=CONFIG["offline"]["solver"]):
    """Figure 9, the two-link Archive LP, using explicit Gurobi variables.

    Input arrays are bits per slot, outputs are bits. Preserve the historical
    peak net addition metric as well as the actual peak cumulative inventory.
    """
    if solver == "cplex":
        from problems.offline_cplex import fixed_path_qkp_totals_cplex
        yield from fixed_path_qkp_totals_cplex(capacities, requests, slot_seconds=slot_seconds)
        return
    if solver != "gurobi":
        raise ValueError("solver must be 'gurobi' or 'cplex'.")
    capacities = np.asarray(capacities, dtype=float)
    if capacities.ndim != 2 or capacities.shape[1] != 2 or slot_seconds <= 0:
        raise ValueError("Expected (slots, 2) generated-key amounts.")
    T = range(len(capacities))
    gp = gurobi_api()
    GRB = gp.GRB
    enabled = capacities.min(axis=1) > 0
    generated = capacities * enabled[:, None]
    with gurobi_model(gp, "Fixed-path QKP") as m:
        r_1 = m.addVars(range(2), T, name="r_1")
        r_2 = m.addVars(range(2), T, name="r_2")
        r_h = m.addVars(T, name="r_h")
        a = m.addVars(range(2), T, lb=-GRB.INFINITY, name="a")
        qkp = m.addVars(range(2), T, name="qkp")
        m.addConstrs((r_1[e, t] <= float(generated[t, e] / slot_seconds) for e in range(2) for t in T), name="capacity")
        m.addConstrs((r_1[e, t] + r_2[e, t] == r_h[t] for e in range(2) for t in T), name="flow")
        m.addConstrs((slot_seconds * r_2[e, t] <= (qkp[e, t-1] if t else 0) for e in range(2) for t in T), name="prior_qkp")
        m.addConstrs((a[e, t] == float(generated[t, e]) - slot_seconds * (r_1[e, t] + r_2[e, t])
                      for e in range(2) for t in T), name="qkp_change")
        m.addConstrs((qkp[e, t] == (qkp[e, t-1] if t else 0) + a[e, t]
                      for e in range(2) for t in T), name="qkp_sequence")
        m.setObjective(slot_seconds * gp.quicksum(r_h[t] for t in T), GRB.MAXIMIZE)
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
                    r_h[t].UB = float(requested[t] / slot_seconds)
                    for e in range(2):
                        r_1[e, t].UB = float(requested[t] / slot_seconds)
                        r_2[e, t].UB = float(requested[t] / slot_seconds)
                m.update()
                m.reset()
                m.optimize()
                if m.Status != GRB.OPTIMAL:
                    raise RuntimeError(f"Fixed-path QKP failed with Gurobi status {m.Status}.")
                served = slot_seconds * sum(r_h[t].X for t in T)
                changes = np.array([[a[e, t].X for e in range(2)] for t in T])
            yield (float(requested.sum()), float(served), float(np.minimum(requested, direct).sum()),
                   float(changes.sum(axis=1).max()), float(np.cumsum(changes, axis=0).sum(axis=1).max()))
