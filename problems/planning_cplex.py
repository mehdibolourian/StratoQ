"""CPLEX flight planning MIQCP, with explicit SOC displacement variables."""
from itertools import combinations
import numpy as np
from config import CONFIG
from problems.planning import _midpoints, _PLANNING
from problems.cplex_backend import cplex_model, configure_cplex, cplex_status


def mip_centers_cplex(positions, offsets, count, prob, time_limit):
    pairs = list(combinations(range(len(positions)), 2))
    # Eq. (4b) places no limit on demands per HAP. One HAP per pair suffices.
    num_haps = min(count, len(pairs))
    dedicated = num_haps == len(pairs)
    offsets, slots, weights = np.unique(offsets, axis=0, return_inverse=True, return_counts=True)
    targets = positions[:, None, :] - offsets[None, :, :]
    max_distance = _PLANNING["max_horizontal_distance_km"]

    # Eq. (4d) — Each position is the chosen mean plus the reference offset.
    # Intersect the archived coordinate bounds over all slots.
    min_coordinate, max_coordinate = _PLANNING["coordinate_bounds_km"]
    lower = min_coordinate - offsets.min(axis=0)
    upper = max_coordinate - offsets.max(axis=0)
    if np.any(lower > upper):
        raise ValueError("The reference trajectory cannot fit within the planning coordinate bounds.")

    with cplex_model("HAP flight planning") as model:
        configure_cplex(model, mip=True, time_limit=time_limit, mip_gap=_PLANNING["mip_gap"], planning=True)

        center = [[model.continuous_var(lb=float(lower[j]), ub=float(upper[j]), name=f"c[{h},{j}]")
                   for j in range(2)] for h in range(num_haps)]

        # Eq. (4b) — One fixed path (GS–HAP–GS) for each GS pair across the horizon.
        z = {(d, h): model.binary_var(name=f"path_{d}_{h}") for d in range(len(pairs)) for h in range(num_haps)}
        for d in range(len(pairs)):
            model.add_constraint(model.sum(z[d, h] for h in range(num_haps)) == 1, ctname=f"one_path[{d}]")
        if dedicated:
            for d in range(len(pairs)):
                z[d, d].lb = 1.0
        else:
            # Interchanging HAP labels leaves the objective unchanged.
            for h in range(num_haps - 1):
                model.add_constraint(center[h][0] <= center[h + 1][0], ctname=f"center_order[{h}]")

        # Eq. (4c), Theorem 1 — Horizontal GS–HAP distance as a second-order cone.
        distance = {(h, s, t): model.continuous_var(ub=max_distance, name=f"ell_{h}_{s}_{t}")
                    for h in range(num_haps) for s in range(len(positions)) for t in range(len(offsets))}
        dx, dy = {}, {}
        for (h, s, t), radius in distance.items():
            dx[h, s, t] = model.continuous_var(lb=-model.infinity, name=f"dx_{h}_{s}_{t}")
            dy[h, s, t] = model.continuous_var(lb=-model.infinity, name=f"dy_{h}_{s}_{t}")
            model.add_constraint(dx[h, s, t] == center[h][0] - float(targets[s, t, 0]))
            model.add_constraint(dy[h, s, t] == center[h][1] - float(targets[s, t, 1]))
            model.add_constraint(dx[h, s, t] ** 2 + dy[h, s, t] ** 2 <= radius ** 2,
                                 ctname=f"distance_cone_{h}_{s}_{t}")

        # Eq. (4a) — Archived g1 uses one maximum over demands and slots.
        # The paper writes the mean of the per-slot maxima. g2 averages over both.
        if prob == "btl":
            bottleneck = model.continuous_var(ub=max_distance, name="bottleneck")
            model.minimize(bottleneck)
        else:
            path_distance = {(d,t): model.continuous_var(ub=max_distance, name=f"path_distance_{d}_{t}")
                             for d in range(len(pairs)) for t in range(len(offsets))}
            model.minimize(model.sum(int(weights[t]) * d_t for (_, t), d_t in path_distance.items()))

        # Theorem 1 — Big-M activates both hop-distance bounds for the selected path.
        for d, pair in enumerate(pairs):
            candidates = (d,) if dedicated else range(num_haps)
            for h in candidates:
                for s in pair:
                    for t in range(len(offsets)):
                        longest_hop = bottleneck if prob == "btl" else path_distance[d, t]
                        model.add_constraint(longest_hop >= distance[h, s, t] - max_distance * (1 - z[d, h]),
                                        ctname=f"selected_hop[{d},{h},{s},{t}]")

        # Start from the midpoint placement in Algorithm 1.
        start = positions[np.asarray(pairs)].mean(axis=1) if dedicated else _midpoints(positions, num_haps)
        start = np.clip(start, lower, upper)
        if not dedicated:
            start = start[np.argsort(start[:, 0], kind='stable')]
        distances = np.linalg.norm(start[:, None, None, :] - targets[None, :, :, :], axis=-1)
        path_hops = np.asarray([np.maximum(distances[:, a], distances[:, b]) for a, b in pairs])
        scores = path_hops.max(axis=2) if prob == 'btl' else np.average(path_hops, axis=2, weights=weights)
        assigned = np.arange(num_haps) if dedicated else scores.argmin(axis=1)
        incumbent = model.new_solution()
        for h, point in enumerate(start):
            for j, variable in enumerate(center[h]):
                incumbent[variable] = float(point[j])
        for (d, h), variable in z.items():
            incumbent[variable] = float(assigned[d] == h)
        for key, variable in distance.items():
            incumbent[variable] = float(distances[key])
            h, s, t = key
            incumbent[dx[key]] = float(start[h, 0] - targets[s, t, 0])
            incumbent[dy[key]] = float(start[h, 1] - targets[s, t, 1])
        chosen = path_hops[np.arange(len(pairs)), assigned]
        if prob == 'btl':
            incumbent[bottleneck] = float(chosen.max())
        else:
            for key, variable in path_distance.items():
                incumbent[variable] = float(chosen[key])

        from docplex.mp.constants import WriteLevel
        model.add_mip_start(incumbent, write_level=WriteLevel.AllVars, complete_vars=True)
        solution = model.solve(log_output=CONFIG["offline"]["solver_log"])
        status = cplex_status(model, solution)
        if solution is None:
            raise RuntimeError(f'CPLEX returned no feasible HAP placement ({status}).')
        centers = [[solution.get_value(variable) for variable in point] for point in center]
        assignments = np.asarray([np.argmax([solution.get_value(z[d, h]) for h in range(num_haps)]) for d in range(len(pairs))])
        # Figure 4 — Recover the horizontal distances from the archived epigraph variables.
        if prob == "btl":
            horizontal = np.asarray([
                [max(solution.get_value(distance[h, a, t]), solution.get_value(distance[h, b, t])) for t in range(len(offsets))]
                for (a, b), h in zip(pairs, assignments)
            ])
            bottleneck_by_slot = np.full(len(slots), solution.get_value(bottleneck))
        else:
            horizontal = np.asarray([[solution.get_value(path_distance[d, t]) for t in range(len(offsets))]
                                     for d in range(len(pairs))])
            bottleneck_by_slot = horizontal.max(axis=0)[slots]
        return np.resize(centers, (count, 2)), assignments, horizontal[:, slots], bottleneck_by_slot, status, model.solve_details.mip_relative_gap

