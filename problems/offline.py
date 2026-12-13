"""Global SEKRET and the paper's offline routing baselines."""

import csv
import os
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, eye, vstack
from runs import tqdm

from demands import generate_demands
from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR, sweep

_OFFLINE = CONFIG["offline"]

FIGURE_11_DEMANDS = sweep("evaluation_sweep")


# SEKRET (Eqs. 5–13)

def fixed_path_qkp_totals(capacities, requests):
    """Yield per-trial totals for the archived full-day single-path QKP LP, in bits."""
    capacity_kb = np.asarray(capacities, dtype=float) / 1000
    slots = len(capacity_kb)
    generated = np.cumsum(capacity_kb, axis=0)
    bounds = np.column_stack((np.zeros(slots), generated.min(axis=1)))

    # Each variable is cumulative end-to-end service by the end of its slot.
    # Slot differences are between zero and the request; neither link may run out of keys.
    slot_difference = eye(slots, format="csr") - eye(slots, k=-1, format="csr")
    constraints = vstack((slot_difference, -slot_difference), format="csr")
    objective = np.zeros(slots)
    objective[-1] = -1
    lower = np.zeros(slots)
    direct_rate = capacity_kb.min(axis=1)

    for request in requests:
        requested = np.asarray(request, dtype=float) / 1000
        cumulative = np.cumsum(requested)
        if np.any(cumulative > bounds[:, 1]):
            result = linprog(objective, A_ub=constraints, b_ub=np.r_[requested, lower],
                             bounds=bounds, method="highs-ds")
            if not result.success:
                raise RuntimeError(f"Fixed-path QKP optimization failed: {result.message}")
            cumulative = result.x
        served_by_slot = np.diff(cumulative, prepend=0)
        net_storage = capacity_kb.sum(axis=1) - 2 * served_by_slot
        inventory = (generated - cumulative[:, None]).sum(axis=1)
        direct = np.minimum(requested, direct_rate).sum()
        yield tuple(1000 * value for value in (
            requested.sum(), cumulative[-1], direct, net_storage.max(), inventory.max(),
        ))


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

    def build(self, size):
        matrix = coo_matrix(
            (self.coefficients, (self.rows, self.columns)), shape=(len(self.lower), size)
        ).tocsc()
        return LinearConstraint(matrix, self.lower, self.upper)


def _sekret(gss, haps, links, demands, f_qkp, problem, slots, theta, demand_active,
            link_active, *, mode, fixed_z=None, time_limit=None, mip_gap=_OFFLINE["mip_gap"], collect_solution=True,
            solver_threads=None):
    if problem not in (1, 2):
        raise ValueError('problem must be 1 (satisfied demands) or 2 (served keys)')
    slots = tuple(slots)
    if not slots or not links or not demands:
        raise ValueError('SEKRET requires at least one slot, link, and demand')
    if theta <= 0:
        raise ValueError('Slot duration must be positive')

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

    # Drop capacities below HiGHS' feasibility tolerance in kb/s.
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
            rate = rates[link_idx, t]
            constraints.add(((fresh[link_idx, d, t], 1) for d in range(num_demands)), upper=rate)
            for d in range(num_demands):
                if not mask[link_idx, d, t]:
                    continue
                term = (fresh[link_idx, d, t], 1)
                if z is not None and fresh[link_idx, d, t] >= 0:
                    constraints.add([term, (z[link_idx, d, t], -rate)], upper=0)
                if order is not None and z[link_idx, d, t] >= 0:
                    constraints.add([
                        (order[n1, d, t], 1), (order[n2, d, t], -1),
                        (z[link_idx, d, t], len(nodes)),
                    ], upper=len(nodes) - 1)
                coordination = [term, (served[d, t], -1)]
                if f_qkp:
                    coordination.append((stored[link_idx, d, t], 1))
                constraints.add(coordination, upper=0)

            if f_qkp:
                previous = [(balance[link_idx, t - 1], -1)] if t else []
                withdrawn = [(stored[link_idx, d, t], 1) for d in range(num_demands)]
                constraints.add(withdrawn + previous, upper=0)
                delta = [(balance[link_idx, t], 1)] + previous + withdrawn
                delta.extend((fresh[link_idx, d, t], 1) for d in range(num_demands))
                if z is None:
                    constraints.equal(delta, rate * schedule[link_idx, :, t].sum())
                else:
                    delta.extend((z[link_idx, d, t], -rate) for d in range(num_demands))
                    constraints.equal(delta)

    # One transmitting connection and one receiving connection per HAP payload.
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

    bounds = Bounds(lower, upper)
    integrality = np.zeros(len(upper), dtype=np.uint8)
    if mode == 'milp':
        integrality[z[z >= 0]] = 1
    if satisfied is not None:
        integrality[satisfied] = 1
    objective = np.zeros(len(upper))
    objective[served] = -1
    options = {'mip_rel_gap': mip_gap}
    if solver_threads is not None:
        options['threads'] = solver_threads
    if time_limit is not None:
        options['time_limit'] = time_limit

    with warnings.catch_warnings():
        # SciPy forwards extra options such as threads directly to HiGHS.
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
        if satisfied is not None:
            primary = np.zeros(len(upper))
            primary[satisfied] = -1
            first = milp(primary, integrality=integrality, bounds=bounds,
                         constraints=constraints.build(len(upper)), options=options)
            if first.x is not None:
                constraints.equal(((i, 1) for i in satisfied), round(-first.fun))
        result = milp(objective, integrality=integrality, bounds=bounds,
                      constraints=constraints.build(len(upper)), options=options)

    gap = getattr(result, 'mip_gap', None)
    dual_bound = getattr(result, 'mip_dual_bound', None)
    status = {0: 'optimal', 1: 'time_limit', 2: 'infeasible', 3: 'unbounded'}.get(result.status, 'error')
    if status == 'optimal' and gap is not None and gap > 1e-9:
        status = 'gap_limit'
    metadata = {
        'status': status,
        'mip_gap': gap,
        'objective_bound': -dual_bound * 1000 * theta if dual_bound is not None else None,
        'solver_message': None if status == 'optimal' else result.message,
    }
    if result.x is None:
        return None, None, None, None, metadata

    def link_demand_values(values, scale=1):
        return {(e, d, t): float(values[e, d, j] * scale)
                for e in range(num_links) for d in range(num_demands) for j, t in enumerate(slots)}

    def solution_values(indices):
        return np.where(indices >= 0, result.x[indices], 0.0)

    served_rates = solution_values(served) * 1000
    if status == 'optimal' and dual_bound is None:
        metadata['objective_bound'] = float(served_rates.sum() * theta)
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
        'u': {d: float(result.x[i]) for d, i in enumerate(satisfied)} if satisfied is not None else {},
    }
    if order is not None:
        solution['o'] = {(n, d, t): float(result.x[order[n, d, j]])
                         for n in range(len(nodes)) for d in range(num_demands)
                         for j, t in enumerate(slots)}
    solution.update(metadata)
    return (solution, *totals)


def offline(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
            *, syst=None, time_limit=_OFFLINE["time_limit_seconds"], mip_gap=_OFFLINE["mip_gap"]):
    """Solve global SEKRET and return (solution, served keys, final stored keys)."""
    if syst is None:
        from setup import syst
    return _sekret(gss, haps, links, demands, f_qkp, problem, syst.T, syst.THETA,
                   demand_active, link_active, mode='milp', time_limit=time_limit, mip_gap=mip_gap)[:3]


def offline_lp(gss, haps, links, demands, f_qkp, problem, Z, demand_active, link_active,
               T_IN, THETA_IN):
    """Allocate keys across the horizon with a fixed activation schedule Z."""
    return _sekret(gss, haps, links, demands, f_qkp, problem, T_IN, THETA_IN,
                   demand_active, link_active, mode='fixed', fixed_z=Z)[:3]


def offline_relaxed(gss, haps, links, demands, f_qkp, problem, demand_active, link_active,
                    *, syst=None):
    """Compute the global LP relaxation's upper bound."""
    if syst is None:
        from setup import syst
    return _sekret(gss, haps, links, demands, f_qkp, problem, syst.T, syst.THETA,
                   demand_active, link_active, mode='relaxed')[:3]


# Offline SCAR-Q and MCR-Q (Algorithms 2–3)


def _one_hap_paths(haps, links, demands):
    edge_index = {(edge.n1, edge.n2): i for i, edge in enumerate(links)}
    return [[(edge_index[item.n1, h], edge_index[h, item.n2], i)
             for i, h in enumerate(haps) if (item.n1, h) in edge_index and (h, item.n2) in edge_index]
            for item in demands]


def _routing_schedule(haps, links, demands, syst, demand_active, link_active, *, algorithm,
                      rng=None, f_qkp=True):
    paths = _one_hap_paths(haps, links, demands)
    rates = np.asarray([edge.K_MAX for edge in links])
    requested = np.asarray([item.K_REQ for item in demands])
    schedule = np.zeros((len(links), len(demands), requested.shape[1]), dtype=np.uint8)
    qkp = np.zeros(len(links))
    for t in syst.T:
        demands_at_t = np.flatnonzero(demand_active[:len(demands), t])
        available = rates[:, t] * syst.THETA
        needed = requested[:, t] * syst.THETA
        feasible = {}
        for d in demands_at_t:
            feasible[d] = [(uplink, downlink, h) for uplink, downlink, h in paths[d]
                           if link_active[uplink, t] and link_active[downlink, t]
                           and (available[uplink] + qkp[uplink]) > 0
                           and (available[downlink] + qkp[downlink]) > 0]
        if algorithm == 'scarq':
            order = sorted(demands_at_t, key=lambda d: (len(feasible[d]), -needed[d]))
            contention = Counter(e for candidates in feasible.values()
                                 for up, down, _ in candidates for e in (up, down))
        else:
            order = rng.permutation(demands_at_t)

        used_haps = set()
        for d in order:
            candidates = [path for path in feasible[d] if path[2] not in used_haps]
            if not candidates:
                continue
            if algorithm == 'scarq':
                up, down, h = min(candidates, key=lambda p: contention[p[0]] + contention[p[1]])
                for edge in (up, down):
                    if qkp[edge] >= needed[d]:
                        qkp[edge] -= needed[d]
                    else:
                        schedule[edge, d, t] = 1
                        if f_qkp:
                            qkp[edge] = max(0, qkp[edge] + available[edge] - needed[d])
            else:
                up, down, h = candidates[rng.integers(len(candidates))]
                schedule[[up, down], d, t] = 1
            if schedule[up, d, t] or schedule[down, d, t]:
                used_haps.add(h)
    return schedule


def _baseline(gss, haps, links, demands, syst, demand_active, link_active, algorithm,
              *, rng=None, f_qkp=True, collect_solution=True, solver_threads=None):
    z = _routing_schedule(haps, links, demands, syst, demand_active, link_active,
                          algorithm=algorithm, rng=rng, f_qkp=f_qkp)
    return _sekret(gss, haps, links, demands, f_qkp, 2, syst.T, syst.THETA,
                   demand_active, link_active, mode='fixed', fixed_z=z,
                   collect_solution=collect_solution, solver_threads=solver_threads)


def offline_scarq_policy(gss, haps, links, demands, syst, demand_active, link_active, *, f_qkp=True):
    return _baseline(gss, haps, links, demands, syst, demand_active, link_active,
                     'scarq', f_qkp=f_qkp)[:3]


# Figure 11 demand sweep

_WORKER_SCENARIOS = {}
OFFLINE_LABELS = {'optimal': 'MIP', 'scarq': 'SCAR-Q', 'mcrq': 'MCR-Q', 'relaxed': 'Relaxed MIP'}
_RESULT_FIELDS = ('topology', 'weather', 'algorithm', 'mean_kbps', 'sample', 'served_keys',
                  'requested_keys', 'stored_keys', 'peak_stored_keys', 'status',
                  'objective_bound', 'mip_gap', 'solver_message')


def _init_solver_worker(scenarios):
    global _WORKER_SCENARIOS
    _WORKER_SCENARIOS = scenarios


def _solve_case(job, scenarios=None):
    topology, weather, mean, algorithm, samples, seed, time_limit, mip_gap = job
    solver_threads = 1 if scenarios is None else None
    if scenarios is None:
        scenarios = _WORKER_SCENARIOS
    gss, haps, links, syst, active_links = scenarios[topology, weather]
    demands = generate_demands(gss, syst, mean_kbps=mean, seed=seed)
    active_demands = np.ones((len(demands), len(syst.T)), dtype=bool)
    requested = sum(d.K_REQ[t] for d in demands for t in syst.T) * syst.THETA
    rows = []
    sequences = np.random.SeedSequence(seed).spawn(samples)
    for sample, sequence in enumerate(sequences, start=1):
        if algorithm in ('scarq', 'mcrq'):
            _, served, stored, peak, metadata = _baseline(
                gss, haps, links, demands, syst, active_demands, active_links,
                algorithm, rng=np.random.default_rng(sequence), collect_solution=False,
                solver_threads=solver_threads,
            )
        else:
            _, served, stored, peak, metadata = _sekret(
                gss, haps, links, demands, True, 2, syst.T, syst.THETA, active_demands,
                active_links, mode='milp' if algorithm == 'optimal' else 'relaxed',
                time_limit=time_limit if algorithm == 'optimal' else None, mip_gap=mip_gap,
                collect_solution=False, solver_threads=solver_threads,
            )
        rows.append(dict(topology=topology, weather=weather, algorithm=algorithm,
                         mean_kbps=mean, sample=sample, served_keys=served, requested_keys=requested,
                         stored_keys=stored, peak_stored_keys=peak, **metadata))
    return rows


def run_offline_experiments(scenarios, mean_demands=FIGURE_11_DEMANDS, *, run_optimal=True,
                            run_scarq=True, run_mcrq=True, run_relaxed=False, output_dir=RESULTS_DIR,
                            workers=DEFAULT_WORKERS, mcr_samples=_OFFLINE["mcr_samples"], time_limit=_OFFLINE["time_limit_seconds"], mip_gap=_OFFLINE["mip_gap"], seed=CONFIG["execution"]["seed"],
                            progress=True):
    """Run enabled Figure 11 algorithms and publish per-algorithm evaluation CSVs."""
    algorithms = [name for name, enabled in (('scarq', run_scarq), ('mcrq', run_mcrq),
                  ('relaxed', run_relaxed), ('optimal', run_optimal)) if enabled]
    means = tuple(mean_demands)
    if mcr_samples < 1:
        raise ValueError('mcr_samples must be positive')
    jobs = [(topology, weather, mean, algorithm, mcr_samples if algorithm == 'mcrq' else 1,
             seed, time_limit, mip_gap)
            for algorithm in algorithms for topology, weather in scenarios for mean in means]
    if not jobs:
        return []
    if workers is None:
        workers = min(os.cpu_count() or 1, 8)
    if workers < 1:
        raise ValueError('workers must be positive')
    files = {}
    results = []
    try:
        for algorithm in algorithms:
            folder = Path(output_dir) / algorithm / 'evaluation'
            folder.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                mode='w', newline='', encoding='utf-8', dir=folder, prefix='runs-', suffix='.partial.csv', delete=False
            )
            writer = csv.DictWriter(handle, fieldnames=_RESULT_FIELDS)
            files[algorithm] = (handle, writer, folder / 'runs.csv')
            writer.writeheader()
        labels = ', '.join(OFFLINE_LABELS[algorithm] for algorithm in algorithms)
        with tqdm(total=len(jobs), desc=f'[Held-out | {labels}]', unit='case', disable=not progress) as bar:
            def save(rows):
                results.extend(rows)
                case = rows[0]
                handle, writer, _ = files[case['algorithm']]
                writer.writerows(rows)
                handle.flush()
                bar.set_postfix_str(f"{OFFLINE_LABELS[case['algorithm']]} | T{case['topology']} | "
                                    f"{case['weather']} | {case['mean_kbps']:g} kbps", refresh=False)
                bar.update()

            if workers == 1:
                for job in jobs:
                    save(_solve_case(job, scenarios))
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                         mp_context=get_context('spawn'), initializer=_init_solver_worker, initargs=(scenarios,)) as pool:
                    futures = [pool.submit(_solve_case, job) for job in jobs]
                    for future in as_completed(futures):
                        save(future.result())
    finally:
        for handle, _, path in files.values():
            handle.close()
            if any(row['algorithm'] == path.parent.parent.name for row in results):
                os.replace(handle.name, path)
            else:
                Path(handle.name).unlink(missing_ok=True)
    return sorted(results, key=lambda row: (row['topology'], row['weather'], row['mean_kbps'],
                                           row['algorithm'], row['sample']))
