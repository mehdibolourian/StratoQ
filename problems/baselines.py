"""SCAR-Q and MCR-Q schedules for global SEKRET (Algorithms 2 and 3)."""

from collections import Counter, defaultdict

import numpy as np

from problems.sekret import solve_sekret


def _one_hap_paths(haps, links, demands):
    outgoing = defaultdict(list)
    hap_index = {hap: i for i, hap in enumerate(haps)}
    for i, edge in enumerate(links):
        outgoing[edge.n1].append((i, edge.n2))
    # The archive enumerates paths in link order, which also breaks contention ties.
    return [[(up, down, hap_index[hap])
             for up, hap in outgoing[d.n1] if hap in hap_index
             for down, dst in outgoing[hap] if dst == d.n2]
            for d in demands]


def scarq_schedule(haps, links, demands, syst, demand_active, link_active, *, f_qkp=True):
    """Build the archived SCAR-Q activation schedule for the fixed SEKRET LP."""
    paths = _one_hap_paths(haps, links, demands)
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
    paths = _one_hap_paths(haps, links, demands)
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


def offline_scarq_policy(gss, haps, links, demands, syst, demand_active, link_active, *, f_qkp=True,
                         collect_solution=True, solver_threads=None, progress=None):
    """SCAR-Q, including the offline SEKRET solve with fixed z."""
    if progress:
        progress("Algorithm 2 · link activations")
    z = scarq_schedule(haps, links, demands, syst, demand_active, link_active, f_qkp=f_qkp)
    return solve_sekret(gss, haps, links, demands, f_qkp, 2, syst.T, syst.THETA, demand_active,
                        link_active, mode="fixed", fixed_z=z, collect_solution=collect_solution,
                        solver_threads=solver_threads, progress=progress)


def offline_mcrq_policy(gss, haps, links, demands, syst, demand_active, link_active, *, rng, f_qkp=True,
                         collect_solution=True, solver_threads=None, progress=None):
    """One Algorithm 3 sample, including the offline SEKRET solve (line 10)."""
    if progress:
        progress("Algorithm 3 · link activations")
    z = mcrq_schedule(haps, links, demands, syst, demand_active, link_active, rng=rng)
    return solve_sekret(gss, haps, links, demands, f_qkp, 2, syst.T, syst.THETA, demand_active,
                        link_active, mode="fixed", fixed_z=z, collect_solution=collect_solution,
                        solver_threads=solver_threads, progress=progress)
