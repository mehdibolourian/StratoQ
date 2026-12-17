"""Global SEKRET formulation from Section IV-A."""

from contextlib import ExitStack

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, eye

from config import CONFIG
from problems.gurobi import gurobi_api, gurobi_model, gurobi_status

_OFFLINE = CONFIG["offline"]


class _Constraints:
    def __init__(self):
        self.rows = []
        self.columns = []
        self.coefficients = []
        self.lower = []
        self.upper = []

    def add(self, terms, lower=-np.inf, upper=np.inf):
        start = len(self.columns)
        for column, coefficient in terms:
            if column >= 0 and coefficient:
                self.rows.append(len(self.lower))
                self.columns.append(column)
                self.coefficients.append(coefficient)
        if len(self.columns) != start or not lower <= 0 <= upper:
            self.lower.append(lower)
            self.upper.append(upper)

    def equal(self, terms, value=0):
        self.add(terms, lower=value, upper=value)

    def add_to(self, model, x, size):
        matrix = coo_matrix(
            (self.coefficients, (self.rows, self.columns)), shape=(len(self.lower), size)
        ).tocsr()
        lower, upper = np.asarray(self.lower), np.asarray(self.upper)
        sense = np.where(lower == upper, "=", "<")
        rows = np.isfinite(upper)
        if rows.any():
            model.addMConstr(matrix[rows], x, sense[rows], upper[rows])
        rows = np.isfinite(lower) & (lower != upper)
        if rows.any():
            model.addMConstr(matrix[rows], x, ">", lower[rows])


def solve_sekret(gss, haps, links, demands, f_qkp, problem, slots, theta, demand_active,
            link_active, *, mode, fixed_z=None, time_limit=None, mip_gap=_OFFLINE["mip_gap"], collect_solution=True,
            solver_threads=None, progress=None):
    """Solve global SEKRET (Section IV-A, Eqs. 5–13) with the specified link activations.

    Use mode="milp" for binary z, "relaxed" for continuous z, or "fixed" for
    a schedule from Algorithms 2–3. Figure 11 maximizes total served keys (13).
    """
    gp = gurobi_api()
    if problem not in (1, 2):
        raise ValueError('problem must be 1 (satisfied demands) or 2 (served keys)')
    slots = tuple(slots)
    if not slots or not links or not demands:
        raise ValueError('SEKRET requires at least one slot, link, and demand')
    if theta <= 0:
        raise ValueError('Slot duration must be positive')
    if progress:
        progress("SEKRET · build constraints (5)–(12)")

    num_links, num_demands, num_slots = len(links), len(demands), len(slots)
    nodes = list(gss) + list(haps)
    node_index = {node: idx for idx, node in enumerate(nodes)}
    outgoing = [[idx for idx, edge in enumerate(links) if edge.n1 == node] for node in nodes]
    incoming = [[idx for idx, edge in enumerate(links) if edge.n2 == node] for node in nodes]
    # Rates are optimized in kbps. QKP balances use the same units per slot.
    rates = np.asarray([edge.K_MAX for edge in links], dtype=float)[:, slots] / 1000
    requested = np.asarray([d.K_REQ for d in demands], dtype=float)[:, slots] / 1000
    active_links = np.asarray(link_active, dtype=bool)[:num_links, slots]
    active_demands = np.asarray(demand_active, dtype=bool)[:num_demands, slots]
    rates = np.where(active_links, rates, 0.0)
    requested = np.where(active_demands, requested, 0.0)
    if not (np.isfinite(rates).all() and np.isfinite(requested).all()):
        raise ValueError('SEKRET requires finite capacities and demands')
    if np.any(rates < 0) or np.any(requested < 0):
        raise ValueError('SEKRET requires nonnegative capacities and demands')

    # Optional numerical cutoff in bits/s.
    rates[rates < _OFFLINE["min_capacity_bps"] / 1000] = 0.0

    mask = active_links[:, None, :] & active_demands[None, :, :]
    shape = (num_links, num_demands, num_slots)
    flow_ub = np.where(mask, requested[None, :, :], 0.0)
    upper = []
    lower = []

    def variables(bound, lb=0.0, *, keep_zeros=False):
        selected = np.ones(bound.shape, dtype=bool) if keep_zeros else bound > 0
        count = int(selected.sum())
        idx = np.full(bound.shape, -1, dtype=np.int32)
        idx[selected] = np.arange(len(upper), len(upper) + count, dtype=np.int32)
        upper.extend(bound[selected])
        lower.extend(np.broadcast_to(lb, bound.shape)[selected])
        return idx

    if mode == 'fixed':
        schedule = np.asarray(fixed_z, dtype=float)[:num_links, :num_demands, :][:, :, slots]
        if schedule.shape != shape or not np.isin(schedule, (0, 1)).all():
            raise ValueError('Z must contain binary assignments indexed by link, demand, and slot')
        schedule = np.where(mask, schedule, 0.0)
        activation = schedule
        z = None
    else:
        activation = mask & (rates[:, None, :] > 0)
        if mode == 'milp':
            for e, edge in enumerate(links):
                for d, item in enumerate(demands):
                    if edge.n2 == item.n1 or edge.n1 == item.n2:
                        activation[e, d] = False
        z = variables(activation.astype(float))
    fresh = variables(np.minimum(flow_ub, rates[:, None, :]) * activation)
    served = variables(requested, keep_zeros=True)
    stored = balance = None
    if f_qkp:
        max_pool = np.cumsum(rates * activation.sum(axis=1), axis=1)
        previous_max = np.concatenate((np.zeros((num_links, 1)), max_pool[:, :-1]), axis=1)
        stored = variables(np.minimum(flow_ub, previous_max[:, None, :]))
        balance = variables(max_pool)
    order = None
    if mode == 'milp':
        order_lb = np.ones((len(nodes), num_demands, num_slots))
        order_ub = np.full(order_lb.shape, len(nodes), dtype=float)
        for idx, item in enumerate(demands):
            order_ub[node_index[item.n1], idx, :] = 1
            order_lb[node_index[item.n2], idx, :] = len(nodes)
        order = variables(order_ub, order_lb)
    satisfied = None
    if problem == 1:
        satisfied = variables((requested.sum(axis=1) > 0).astype(float), keep_zeros=True)

    constraints = _Constraints()
    for link_idx, edge in enumerate(links):
        n1, n2 = node_index[edge.n1], node_index[edge.n2]
        for t in range(num_slots):
            # Eq. (10) — Link capacity and fresh keys.
            rate = rates[link_idx, t]
            fresh_at_t = fresh[link_idx, :, t]
            constraints.add(((index, 1) for index in fresh_at_t if index >= 0), upper=rate)
            flow_at_t = fresh_at_t >= 0
            if f_qkp:
                flow_at_t |= stored[link_idx, :, t] >= 0
            if order is not None:
                flow_at_t |= z[link_idx, :, t] >= 0
            for d in np.flatnonzero(flow_at_t):
                term = (fresh[link_idx, d, t], 1)
                if z is not None and fresh[link_idx, d, t] >= 0:
                    constraints.add([term, (z[link_idx, d, t], -rate)], upper=0)
                if order is not None and z[link_idx, d, t] >= 0:
                    # Eqs. (6)–(7) — Order increases along a directed activation.
                    constraints.add([
                        (order[n1, d, t], 1), (order[n2, d, t], -1),
                        (z[link_idx, d, t], len(nodes)),
                    ], upper=len(nodes) - 1)
                # Eq. (11) — End-to-end service bounds each link's flow.
                coordination = [term, (served[d, t], -1)]
                if f_qkp:
                    coordination.append((stored[link_idx, d, t], 1))
                constraints.add(coordination, upper=0)

            if f_qkp:
                # Eq. (9) — Withdraw from the preceding balance and update the pool.
                previous = [(balance[link_idx, t - 1], -1)] if t else []
                withdrawn = [(index, 1) for index in stored[link_idx, :, t] if index >= 0]
                constraints.add(withdrawn + previous, upper=0)
                delta = [(balance[link_idx, t], 1)] + previous + withdrawn
                delta.extend((index, 1) for index in fresh_at_t if index >= 0)
                if z is None:
                    constraints.equal(delta, rate * schedule[link_idx, :, t].sum())
                else:
                    delta.extend((z[link_idx, d, t], -rate) for d in range(num_demands))
                    constraints.equal(delta)

    # Eq. (8) — One active TX and one active RX per HAP by default.
    for h in haps:
        n = node_index[h]
        for edge_indices, limit in ((outgoing[n], h.N_TX), (incoming[n], h.N_RX)):
            for t in range(num_slots):
                if z is None:
                    if schedule[edge_indices, :, t].sum() > limit:
                        raise ValueError(f'Z exceeds the TX/RX limit of {h.tag} in slot {slots[t]}')
                else:
                    constraints.add(
                        ((z[e, d, t], 1) for e in edge_indices for d in range(num_demands)),
                        upper=limit,
                    )

    # Eq. (5) — Flow conservation at the source, destination and intermediate nodes.
    for d, item in enumerate(demands):
        for t in range(num_slots):
            if not active_demands[d, t]:
                continue
            for n, node in enumerate(nodes):
                flow = []
                for edge_indices, sign in ((outgoing[n], 1), (incoming[n], -1)):
                    flow.extend((fresh[e, d, t], sign) for e in edge_indices)
                    if f_qkp:
                        flow.extend((stored[e, d, t], sign) for e in edge_indices)
                if node == item.n1:
                    flow.append((served[d, t], -1))
                elif node == item.n2:
                    flow.append((served[d, t], 1))
                constraints.equal(flow)
        if satisfied is not None:
            constraints.add(
                [(served[d, t], -1) for t in range(num_slots)]
                + [(satisfied[d], requested[d].sum())], upper=0,
            )

    # Eq. (12) is the upper bound on served. Eq. (13) maximizes its sum.
    vtype = np.full(len(upper), gp.GRB.CONTINUOUS)
    if mode == 'milp':
        vtype[z[z >= 0]] = gp.GRB.BINARY
    if satisfied is not None:
        vtype[satisfied] = gp.GRB.BINARY
    objective = np.zeros(len(upper))
    objective[served] = 1
    use_lp = mode != "milp" and problem == 2
    with gurobi_model(gp, 'SEKRET', threads=solver_threads) as model:
        if time_limit is not None:
            model.Params.TimeLimit = time_limit
        if not use_lp:
            model.Params.MIPGap = mip_gap
        x = model.addMVar(len(upper), lb=np.asarray(lower), ub=np.asarray(upper), vtype=vtype)
        constraints.add_to(model, x, len(upper))
        if progress:
            progress(f"SEKRET {'LP' if use_lp else 'MILP'} · Gurobi · maximize total served keys (13)")
        if satisfied is not None:
            # The optional satisfaction objective precedes the served-key objective.
            satisfaction = x[satisfied].sum()
            model.setObjective(satisfaction, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.SolCount:
                model.addConstr(satisfaction == round(model.ObjVal))
        model.setObjective(objective @ x, gp.GRB.MAXIMIZE)
        model.optimize()

        status = gurobi_status(gp.GRB, model.Status)
        gap = model.MIPGap if model.IsMIP and model.SolCount else None
        bound = model.ObjBound if model.IsMIP else (model.ObjVal if status == 'optimal' else None)
        if status == 'optimal' and gap is not None and gap > 1e-9:
            status = 'gap_limit'
        metadata = {
            'status': status,
            'mip_gap': gap if gap is None or np.isfinite(gap) else None,
            'objective_bound': bound * 1000 * theta if bound is not None and np.isfinite(bound) else None,
            'solver_message': None if status == 'optimal' else f'Gurobi status {model.Status} ({status})',
        }
        values = x.X if model.SolCount else None
    if values is None:
        return None, None, None, None, metadata

    def link_demand_values(values, scale=1):
        return {(e, d, t): float(values[e, d, j] * scale)
                for e in range(num_links) for d in range(num_demands) for j, t in enumerate(slots)}

    def solution_values(indices):
        return np.where(indices >= 0, values[indices], 0.0)

    served_rates = solution_values(served) * 1000
    pool = solution_values(balance) * 1000 * theta if f_qkp else np.zeros((num_links, num_slots))
    totals = (float(served_rates.sum() * theta), float(pool[:, -1].sum()),
              float(pool.sum(axis=0).max()), metadata)
    if not collect_solution:
        return (None, *totals)
    changes = np.diff(pool, axis=1, prepend=0)
    solution = {
        'r_1': link_demand_values(solution_values(fresh), 1000),
        'r_2': link_demand_values(solution_values(stored), 1000) if f_qkp else link_demand_values(np.zeros(shape)),
        'r_h': {(d, t): float(served_rates[d, j])
                for d in range(num_demands) for j, t in enumerate(slots)},
        'a': {(e, t): float(changes[e, j]) for e in range(num_links) for j, t in enumerate(slots)},
        'z': link_demand_values(schedule if z is None else solution_values(z)),
        'u': {d: float(values[i]) for d, i in enumerate(satisfied)} if satisfied is not None else {},
    }
    if order is not None:
        solution['o'] = {(n, d, t): float(values[order[n, d, j]])
                         for n in range(len(nodes)) for d in range(num_demands)
                         for j, t in enumerate(slots)}
    solution.update(metadata)
    return (solution, *totals)


def offline(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
            *, syst=None, time_limit=_OFFLINE["time_limit_seconds"], mip_gap=_OFFLINE["mip_gap"]):
    """Solve global SEKRET and return (solution, served keys, final stored keys)."""
    if syst is None:
        from setup import make_system

        syst = make_system()
    return solve_sekret(gss, haps, links, demands, f_qkp, problem, syst.T, syst.THETA,
                   demand_active, link_active, mode='milp', time_limit=time_limit, mip_gap=mip_gap)[:3]


def offline_lp(gss, haps, links, demands, f_qkp, problem, Z, demand_active, link_active,
               T_IN, THETA_IN):
    """Allocate keys across the horizon with a fixed activation schedule Z."""
    return solve_sekret(gss, haps, links, demands, f_qkp, problem, T_IN, THETA_IN,
                   demand_active, link_active, mode='fixed', fixed_z=Z)[:3]


def offline_relaxed(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
                    *, syst=None):
    """Compute the global LP relaxation's upper bound."""
    if syst is None:
        from setup import make_system

        syst = make_system()
    return solve_sekret(gss, haps, links, demands, f_qkp, problem, syst.T, syst.THETA,
                   demand_active, link_active, mode='relaxed')[:3]


# Figure 9 — Single-demand, two-link reduction of the archived fixed-activation LP.


def _fixed_path_model(gp, capacities, requested, slot_seconds, stack):
    model = stack.enter_context(gurobi_model(gp, "Fixed-path QKP"))
    slots = len(requested)
    rates = capacities.T / slot_seconds
    enabled = rates.min(axis=0) > 0
    demand_rate = requested / slot_seconds

    # Preserve the archive's column order. Alternate fresh and stored rates by link and slot.
    flow = model.addMVar((2, slots, 2), name="link_rate")
    served = model.addMVar(slots, name="served_rate")
    added = model.addMVar((2, slots), lb=-gp.GRB.INFINITY, ub=capacities.T, name="qkp_added")
    fresh, stored = flow[:, :, 0], flow[:, :, 1]
    link_rate = fresh + stored

    # Eqs. (10), (5), and (11) — Link capacities, end-to-end flow, and SKR coordination.
    model.addConstr(fresh <= rates, name="fresh_capacity")
    model.addConstr(link_rate[0] == served, name="source_flow")
    model.addConstr(link_rate[1] == served, name="destination_flow")
    model.addConstr(link_rate[1] == link_rate[0], name="hap_flow")
    for edge in range(2):
        model.addConstr(served >= link_rate[edge], name=f"flow_coordination[{edge}]")
    # Eq. (10) — Fix the archived greedy activation on both links.
    fresh_limit = model.addConstr(fresh <= np.broadcast_to(demand_rate * enabled, rates.shape),
                                  name="activation")

    # Eq. (9) — Withdraw only from keys stored in earlier slots.
    previous = csr_matrix(np.tri(slots, k=-1))
    inclusive = previous + eye(slots, format="csr")
    model.addConstr(stored[:, 0] == 0, name="empty_initial_pool")
    if slots > 1:
        for edge in range(2):
            model.addConstr(previous[1:] @ added[edge] >= slot_seconds * stored[edge, 1:],
                            name=f"prior_pool[{edge}]")
    model.addConstr(added == capacities.T * enabled - slot_seconds * link_rate, name="qkp_change")
    for edge in range(2):
        model.addConstr(inclusive @ added[edge] >= 0, name=f"nonnegative_pool[{edge}]")
    model.setObjective(slot_seconds * served.sum(), gp.GRB.MAXIMIZE)
    model.update()
    return model, flow, served, added, fresh_limit, enabled


def fixed_path_qkp_totals(capacities, requests, *, slot_seconds=1):
    """Yield Figure 9 service and QKP totals in bits with the archived Gurobi LP."""
    capacities = np.asarray(capacities, dtype=float)
    generated = np.cumsum(capacities, axis=0)
    available = generated.min(axis=1)
    direct = capacities.min(axis=1)
    lp = None

    with ExitStack() as stack:
        for request in requests:
            requested = np.asarray(request, dtype=float)
            cumulative = np.cumsum(requested)
            if np.any(cumulative > available):
                if lp is None:
                    gp = gurobi_api()
                    lp = _fixed_path_model(gp, capacities, requested, slot_seconds, stack)
                model, flow, served, added, fresh_limit, enabled = lp
                # Eq. (12) — Update request limits for this trial. Use a fresh solve as in the archive.
                limit = requested / slot_seconds
                flow.UB = np.broadcast_to(limit[None, :, None], flow.shape)
                served.UB = limit
                fresh_limit.RHS = np.broadcast_to(limit * enabled, (2, len(limit)))
                model.update()
                model.reset()
                model.optimize()
                if model.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f"Fixed-path QKP failed with Gurobi status {model.Status}.")
                served_total = slot_seconds * served.X.sum()
                changes = added.X.T
            else:
                served_total = requested.sum()
                changes = capacities - requested[:, None]
            yield (requested.sum(), served_total, np.minimum(requested, direct).sum(),
                   changes.sum(axis=1).max(), np.cumsum(changes, axis=0).sum(axis=1).max())
