"""HAP flight planning for the fleet-size study in Figure 4."""

from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from balloon_qnet import transmittance_simulation as ts
from mobility import latlon_to_tangent, tangent_to_latlon

from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR
from problems.gurobi import gurobi_api, gurobi_model, gurobi_status

_PLANNING = CONFIG["planning"]
_NETWORK = CONFIG["network"]
_ORIGIN = _PLANNING["origin"]


def _reference(gss, haps, syst=None):
    if len(gss) < 2 or not haps:
        raise ValueError('Flight planning requires two ground stations and at least one HAP')
    slots = tuple(syst.T) if syst is not None else tuple(range(len(haps[0].lg)))
    if not slots:
        raise ValueError('Flight planning requires at least one time slot')
    # Eqs. (4c)–(4d) — Project stations to the tangent plane and center the reference track.
    positions = np.asarray([latlon_to_tangent(g.lg, g.la, *_ORIGIN) for g in gss])
    first = haps[0]
    coordinates = np.asarray([latlon_to_tangent(first.lg[t], first.la[t], *_ORIGIN) for t in slots])
    offsets = coordinates - coordinates.mean(axis=0)
    altitudes = np.asarray([first.H[t] for t in slots])
    return positions, offsets, altitudes, slots


def _key_rate(distance, altitude):
    if altitude <= 0 or distance >= _PLANNING["horizon_fraction"] * np.sqrt((_NETWORK["earth_radius_km"] + altitude) ** 2
                                                   - _NETWORK["earth_radius_km"] ** 2):
        return 0.0
    efficiency = ts.channel_theory(direction='downlink', gs_alt=_NETWORK["ground_altitude_km"], hap_alt=altitude,
                                   distance=distance, n_correction=_PLANNING["corrections"], params_in=ts.params)
    return float(ts.skr_from_eta(efficiency, bound=CONFIG["channel"]["bound"]))


def _evaluate(positions, offsets, altitude, centers, assignments=None):
    pairs = np.asarray(list(combinations(range(len(positions)), 2)))
    tracks = centers[:, None, :] + offsets[None, :, :]
    horizontal = np.linalg.norm(positions[:, None, None, :] - tracks[None, :, :, :], axis=-1)
    distances = np.sqrt(np.maximum(horizontal[pairs[:, 0]], horizontal[pairs[:, 1]]) ** 2 + altitude ** 2)
    pair_index = np.arange(len(pairs))
    if assignments is None:
        by_bottle = distances.max(axis=-1).argmin(axis=1)
        by_mean = distances.mean(axis=-1).argmin(axis=1)
    else:
        by_bottle = by_mean = assignments
    bottlenecks = distances[pair_index, by_bottle]
    bottle_slot = np.unravel_index(bottlenecks.argmax(), bottlenecks.shape)[1]
    return {
        'dist_bottle': float(bottlenecks.max()),
        'dist_avg': float(distances[pair_index, by_mean].mean()),
        'alt_bottle': float(altitude[bottle_slot]),
        'mean_alt': float(altitude.mean()),
        'assign_btl': dict(zip(map(tuple, pairs), by_bottle.tolist())),
        'assign_avg': dict(zip(map(tuple, pairs), by_mean.tolist())),
    }


def _placement(reference, centers, haps, *, assignments=None, metrics=None):
    positions, offsets, altitude, slots = reference
    if metrics is None:
        metrics = _evaluate(positions, offsets, altitude, centers, assignments)
    tracks = centers[:, None, :] + offsets[None, :, :]
    solution = {'c1': {}, 'c2': {}, **metrics}
    for h, track in enumerate(tracks):
        for t, (x, y) in zip(slots, track):
            solution['c1'][h, t], solution['c2'][h, t] = float(x), float(y)
            if haps is not None:
                haps[h].lg[t], haps[h].la[t] = tangent_to_latlon(x, y, *_ORIGIN)
    return (solution, _key_rate(metrics['dist_bottle'], metrics['alt_bottle']),
            _key_rate(metrics['dist_avg'], metrics['mean_alt']))


# Algorithm 1 and the structured/unstructured baselines


def _midpoints(positions, count):
    # Algorithm 1, lines 7–10 — Place HAPs at the midpoints of the farthest pairs first.
    pairs = np.asarray(list(combinations(range(len(positions)), 2)))
    separation = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    midpoints = positions[pairs[np.argsort(-separation, kind='stable')]].mean(axis=1)
    return np.resize(midpoints, (count, 2))


def _honeycomb(positions, count, margin):
    # Section III honeycomb baseline — Choose grid centers nearest the bounding box center.
    lower = positions.min(axis=0) - margin
    upper = positions.max(axis=0) + margin
    center = (lower + upper) / 2
    width, height = upper - lower
    spacing = np.sqrt(2 * width * height / (np.sqrt(3) * count))
    if count == 1:
        return center[None, :]
    if spacing == 0:
        return np.linspace(lower, upper, count + 2)[1:-1]
    for _ in range(20):
        row_step = np.sqrt(3) * spacing / 2
        rows = np.arange(int(height / row_step) + 1)
        columns = np.arange(int(width / spacing) + 1)
        x = spacing * (columns[None, :] + (rows[:, None] % 2) / 2)
        y = np.broadcast_to(row_step * rows[:, None], x.shape)
        grid = np.column_stack((x.ravel(), y.ravel()))
        grid = grid[grid[:, 0] <= width + 1e-9] + lower
        if len(grid) >= count:
            break
        spacing *= 0.85
    if len(grid) < count:
        grid = np.vstack((grid, np.repeat(center[None, :], count - len(grid), axis=0)))
    nearest = np.argsort(np.linalg.norm(grid - center, axis=1), kind='stable')[:count]
    return grid[nearest]


def _random_placement(reference, count, prob, n_iters, seed, margin):
    if prob not in ('btl', 'avg') or n_iters < 1:
        raise ValueError("Use prob='btl' or 'avg' and at least one random trial")
    positions, offsets, altitude, _ = reference
    lower, upper = positions.min(axis=0) - margin, positions.max(axis=0) + margin
    rng = np.random.default_rng(seed)
    trials = []
    best = None
    field = 'dist_bottle' if prob == 'btl' else 'dist_avg'
    for trial in range(n_iters):
        centers = rng.uniform(lower, upper, size=(count, 2))
        metrics = _evaluate(positions, offsets, altitude, centers)
        trials.append({'sample': trial + 1, 'dist_bottle': metrics['dist_bottle'],
                       'dist_avg': metrics['dist_avg']})
        if best is None or metrics[field] < best[1][field]:
            best = centers, metrics
    return best[0], best[1], trials


def placement_greedy(gss, haps, links, *, syst=None):
    reference = _reference(gss, haps, syst)
    return _placement(reference, _midpoints(reference[0], len(haps)), haps)


def placement_kmeans(gss, haps, links, *, syst=None):
    reference = _reference(gss, haps, syst)
    positions = reference[0]
    # Algorithm 1, lines 4–6 — Cluster GSs before applying the pair-midpoint rule.
    groups = min(len(positions), int(np.ceil((1 + np.sqrt(1 + 8 * len(haps))) / 2)))
    with threadpool_limits(limits=1):
        centroids = KMeans(n_clusters=groups, random_state=_PLANNING["placement_seed"], n_init=_PLANNING["kmeans_initializations"]).fit(positions).cluster_centers_
    return _placement(reference, _midpoints(centroids, len(haps)), haps)


def placement_random(gss, haps, links, prob='avg', n_iters=_PLANNING['random_trials'], seed=_PLANNING['placement_seed'],
                     margin_km=_PLANNING['margin_km'], *, syst=None):
    reference = _reference(gss, haps, syst)
    centers, metrics, trials = _random_placement(reference, len(haps), prob, n_iters, seed, margin_km)
    solution, bottle, average = _placement(reference, centers, haps, metrics=metrics)
    return {**solution, 'random_runs': trials}, bottle, average


def placement_honeycomb(gss, haps, links, prob='avg', margin_km=_PLANNING['margin_km'], *, syst=None):
    reference = _reference(gss, haps, syst)
    return _placement(reference, _honeycomb(reference[0], len(haps), margin_km), haps)


# Section III — Flight planning (Eq. 4 and Theorem 1)


def _mip_centers(positions, offsets, count, prob, time_limit):
    gp = gurobi_api()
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

    with gurobi_model(gp, "HAP flight planning") as model:
        model.Params.TimeLimit = time_limit
        model.Params.MIPGap = _PLANNING["mip_gap"]
        model.Params.MIPFocus = 0
        model.Params.Heuristics = 0.1
        model.Params.ImproveStartTime = _PLANNING["improve_start_seconds"]

        center = [[model.addVar(lb=float(lower[j]), ub=float(upper[j]), name=f"c[{h},{j}]")
                   for j in range(2)] for h in range(num_haps)]

        # Eq. (4b) — One fixed path (GS–HAP–GS) for each GS pair across the horizon.
        z = model.addVars(len(pairs), num_haps, vtype=gp.GRB.BINARY, name="path")
        for d in range(len(pairs)):
            model.addConstr(z.sum(d, "*") == 1, name=f"one_path[{d}]")
        if dedicated:
            for d in range(len(pairs)):
                z[d, d].LB = 1.0
        else:
            # Interchanging HAP labels leaves the objective unchanged.
            for h in range(num_haps - 1):
                model.addConstr(center[h][0] <= center[h + 1][0], name=f"center_order[{h}]")

        # Eq. (4c), Theorem 1 — Horizontal GS–HAP distance as a second-order cone.
        distance = model.addVars(num_haps, len(positions), len(offsets), ub=max_distance, name="ell")
        for (h, s, t), radius in distance.items():
            dx = center[h][0] - float(targets[s, t, 0])
            dy = center[h][1] - float(targets[s, t, 1])
            model.addQConstr(dx * dx + dy * dy <= radius * radius, name=f"distance_cone[{h},{s},{t}]")

        # Eq. (4a) — Archived g1 uses one maximum over demands and slots.
        # The paper writes the mean of the per-slot maxima. g2 averages over both.
        if prob == "btl":
            bottleneck = model.addVar(ub=max_distance, name="bottleneck")
            model.setObjective(bottleneck, gp.GRB.MINIMIZE)
        else:
            path_distance = model.addVars(len(pairs), len(offsets), ub=max_distance, name="path_distance")
            model.setObjective(
                gp.quicksum(int(weights[t]) * d_t for (_, t), d_t in path_distance.items()),
                gp.GRB.MINIMIZE,
            )

        # Theorem 1 — Big-M activates both hop-distance bounds for the selected path.
        for d, pair in enumerate(pairs):
            candidates = (d,) if dedicated else range(num_haps)
            for h in candidates:
                for s in pair:
                    for t in range(len(offsets)):
                        longest_hop = bottleneck if prob == "btl" else path_distance[d, t]
                        model.addConstr(longest_hop >= distance[h, s, t] - max_distance * (1 - z[d, h]),
                                        name=f"selected_hop[{d},{h},{s},{t}]")

        # Start from the midpoint placement in Algorithm 1.
        start = positions[np.asarray(pairs)].mean(axis=1) if dedicated else _midpoints(positions, num_haps)
        start = np.clip(start, lower, upper)
        if not dedicated:
            start = start[np.argsort(start[:, 0], kind='stable')]
        distances = np.linalg.norm(start[:, None, None, :] - targets[None, :, :, :], axis=-1)
        path_hops = np.asarray([np.maximum(distances[:, a], distances[:, b]) for a, b in pairs])
        scores = path_hops.max(axis=2) if prob == 'btl' else np.average(path_hops, axis=2, weights=weights)
        assigned = np.arange(num_haps) if dedicated else scores.argmin(axis=1)
        for h, point in enumerate(start):
            for j, variable in enumerate(center[h]):
                variable.Start = float(point[j])
        for (d, h), variable in z.items():
            variable.Start = float(assigned[d] == h)
        for key, variable in distance.items():
            variable.Start = float(distances[key])
        chosen = path_hops[np.arange(len(pairs)), assigned]
        if prob == 'btl':
            bottleneck.Start = float(chosen.max())
        else:
            for key, variable in path_distance.items():
                variable.Start = float(chosen[key])

        model.optimize()
        status = gurobi_status(gp.GRB, model.Status)
        if not model.SolCount:
            raise RuntimeError(f'Gurobi returned no feasible HAP placement ({status}).')
        centers = [[variable.X for variable in point] for point in center]
        assignments = np.asarray([np.argmax([z[d, h].X for h in range(num_haps)]) for d in range(len(pairs))])
        # Figure 4 — Recover the horizontal distances from the archived epigraph variables.
        if prob == "btl":
            horizontal = np.asarray([
                [max(distance[h, a, t].X, distance[h, b, t].X) for t in range(len(offsets))]
                for (a, b), h in zip(pairs, assignments)
            ])
            bottleneck_by_slot = np.full(len(slots), bottleneck.X)
        else:
            horizontal = np.asarray([[path_distance[d, t].X for t in range(len(offsets))]
                                     for d in range(len(pairs))])
            bottleneck_by_slot = horizontal.max(axis=0)[slots]
        return np.resize(centers, (count, 2)), assignments, horizontal[:, slots], bottleneck_by_slot, status, model.MIPGap


def placement_path_lower(gss, haps, links, prob, *, syst=None, time_limit=_PLANNING["time_limit_seconds"], solver=CONFIG["offline"]["solver"]):
    """Solve the archived Gurobi g1 or g2 placement model for Figure 4."""
    if prob not in ('btl', 'avg'):
        raise ValueError("prob must be 'btl' or 'avg'")
    reference = _reference(gss, haps, syst)

    if solver == "cplex":
        from problems.planning_cplex import mip_centers_cplex
        solve = mip_centers_cplex
    elif solver == "gurobi":
        solve = _mip_centers
    else:
        raise ValueError("solver must be gurobi or cplex.")
    centers, assignments, horizontal, bottleneck, status, gap = solve(
        *reference[:2], len(haps), prob, time_limit,
    )
    # Add the reference altitude after the horizontal optimization and evaluate Eq. (1).
    altitude = reference[2]
    longest = np.hypot(bottleneck, altitude)
    by_pair = dict(zip(combinations(range(len(gss)), 2), assignments.tolist()))
    metrics = dict(dist_bottle=float(longest.max()), alt_bottle=float(altitude[longest.argmax()]),
                   dist_avg=float(np.hypot(horizontal, altitude).mean()), mean_alt=float(altitude.mean()),
                   assign_btl=by_pair, assign_avg=by_pair)
    solution, bottle, average = _placement(reference, centers, haps, metrics=metrics)
    return {**solution, 'status': status, 'mip_gap': gap}, bottle, average


