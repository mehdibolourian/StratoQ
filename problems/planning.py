"""HAP flight planning for the fleet-size study in Figure 4."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from runs import tqdm

from balloon_qnet import transmittance_simulation as ts
from mobility import latlon_to_tangent, tangent_to_latlon

from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR

_PLANNING = CONFIG["planning"]
_NETWORK = CONFIG["network"]
_ORIGIN = _PLANNING["origin"]


def _reference(gss, haps, syst=None):
    if len(gss) < 2 or not haps:
        raise ValueError('Flight planning requires two ground stations and at least one HAP')
    slots = tuple(syst.T) if syst is not None else tuple(range(len(haps[0].lg)))
    if not slots:
        raise ValueError('Flight planning requires at least one time slot')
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
    pairs = np.asarray(list(combinations(range(len(positions)), 2)))
    separation = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    midpoints = positions[pairs[np.argsort(-separation, kind='stable')]].mean(axis=1)
    return np.resize(midpoints, (count, 2))


def _honeycomb(positions, count, margin):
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


# Mixed-integer second-order cone planning (Eq. 4)


def _mip_centers(positions, offsets, count, prob, time_limit):
    try:
        from pyscipopt import Model, quicksum
    except ImportError as exc:
        raise RuntimeError('Install PySCIPOpt to run the Figure 4 MIP curves.') from exc

    pairs = list(combinations(range(len(positions)), 2))
    # There is no per-HAP routing limit in Eq. 4, and one HAP per pair suffices.
    num_haps = min(count, len(pairs))
    dedicated = num_haps == len(pairs)
    offsets, weights = np.unique(offsets, axis=0, return_counts=True)
    targets = positions[:, None, :] - offsets[None, :, :]
    lower = targets.min(axis=(0, 1))
    upper = targets.max(axis=(0, 1))
    max_distance = float(np.linalg.norm(upper - lower))
    model = Model('HAP flight planning')
    model.hideOutput()
    model.setRealParam('limits/time', time_limit)
    model.setRealParam('limits/gap', 0.01)
    model.setIntParam('parallel/maxnthreads', 1)

    c = [[model.addVar(lb=float(lower[j]), ub=float(upper[j])) for j in range(2)]
         for _ in range(num_haps)]
    z = [[model.addVar(vtype='BINARY') for _ in range(num_haps)] for _ in pairs]
    for assigned in z:
        model.addCons(quicksum(assigned) == 1)
    if dedicated:
        for d, row in enumerate(z):
            model.addCons(row[d] == 1)
    else:
        for h in range(num_haps - 1):
            model.addCons(c[h][0] <= c[h + 1][0])
    distance = {}
    for h in range(num_haps):
        for s in range(len(positions)):
            for t in range(len(offsets)):
                radius = model.addVar(ub=max_distance)
                dx = c[h][0] - float(targets[s, t, 0])
                dy = c[h][1] - float(targets[s, t, 1])
                model.addCons(dx * dx + dy * dy <= radius * radius)
                distance[h, s, t] = radius

    worst = [[model.addVar(ub=max_distance) for _ in offsets]
             for _ in range(1 if prob == 'btl' else len(pairs))]
    for d, pair in enumerate(pairs):
        target = worst[0 if prob == 'btl' else d]
        for h in (range(d, d + 1) if dedicated else range(num_haps)):
            for j in pair:
                for t, radius in enumerate(target):
                    model.addCons(radius >= distance[h, j, t] - max_distance * (1 - z[d][h]))
    model.setObjective(quicksum(int(weight) * v for row in worst for weight, v in zip(weights, row)))

    start = positions[np.asarray(pairs)].mean(axis=1) if dedicated else _midpoints(positions, num_haps)
    if not dedicated:
        start = start[np.argsort(start[:, 0], kind='stable')]
    distances = np.linalg.norm(start[:, None, None, :] - targets[None, :, :, :], axis=-1)
    bottlenecks = np.asarray([np.maximum(distances[:, a], distances[:, b]) for a, b in pairs])
    scores = bottlenecks.max(axis=2) if prob == 'btl' else np.average(bottlenecks, axis=2, weights=weights)
    assigned = np.arange(num_haps) if dedicated else scores.argmin(axis=1)
    chosen = bottlenecks[np.arange(len(pairs)), assigned]
    worst_start = chosen.max(axis=0, keepdims=True) if prob == 'btl' else chosen
    incumbent = model.createSol()
    for h, point in enumerate(start):
        for j, v in enumerate(c[h]):
            model.setSolVal(incumbent, v, float(point[j]))
    for d, row in enumerate(z):
        for h, v in enumerate(row):
            model.setSolVal(incumbent, v, float(assigned[d] == h))
    for key, v in distance.items():
        model.setSolVal(incumbent, v, float(distances[key]))
    for row, values in zip(worst, worst_start):
        for v, value in zip(row, values):
            model.setSolVal(incumbent, v, float(value))
    model.addSol(incumbent)
    model.optimize()
    status = str(model.getStatus())
    if model.getNSols() == 0:
        raise RuntimeError(f'SCIP returned no feasible HAP placement ({status}).')
    solution = model.getBestSol()
    centers = [[model.getSolVal(solution, v) for v in point] for point in c]
    assignments = np.asarray([np.argmax([model.getSolVal(solution, v) for v in row]) for row in z])
    return np.resize(centers, (count, 2)), assignments, status, model.getGap()


def placement_path_lower(gss, haps, links, prob, *, syst=None, time_limit=_PLANNING["time_limit_seconds"]):
    """Solve the paper's bottleneck (g1) or average (g2) planning problem."""
    if prob not in ('btl', 'avg'):
        raise ValueError("prob must be 'btl' or 'avg'")
    reference = _reference(gss, haps, syst)
    centers, assignments, status, gap = _mip_centers(*reference[:2], len(haps), prob, time_limit)
    solution, bottle, average = _placement(reference, centers, haps, assignments=assignments)
    return {**solution, 'status': status, 'mip_gap': gap}, bottle, average


# Figure 4 fleet-size sweep


def _planning_case(gnodes, template, syst, count, algorithm, time_limit):
    haps = [deepcopy(template) for _ in range(count)]
    if algorithm.startswith('mip'):
        prob = 'btl' if algorithm == 'mip_g1' else 'avg'
        result = placement_path_lower(gnodes, haps, [], prob, syst=syst, time_limit=time_limit)
    elif algorithm.startswith('random'):
        prob = 'btl' if algorithm == 'random_btl' else 'avg'
        result = placement_random(gnodes, haps, [], prob, syst=syst)
    else:
        plans = {'greedy': placement_greedy, 'kmeans': placement_kmeans,
                 'honeycomb': placement_honeycomb}
        result = plans[algorithm](gnodes, haps, [], syst=syst)
    solution, bottle, average = result
    row = dict(algorithm=algorithm, hap_count=count, bottleneck_skr=bottle, average_skr=average,
               status=solution.get('status', 'complete'), mip_gap=solution.get('mip_gap'))
    return row, solution.get('random_runs', []), haps if algorithm == 'greedy' and count == _PLANNING["map_hap_count"] else None


def run_planning_study(gnodes, hnodes, syst, *, hap_counts=range(_PLANNING["hap_count_min"], _PLANNING["hap_count_max"] + 1),
                       run_mip=_PLANNING["run_mip"],
                       output_dir=RESULTS_DIR, workers=DEFAULT_WORKERS, time_limit=_PLANNING["time_limit_seconds"], show=True, progress=True):
    """Save fleet-size runs and make the three Figure 4 panels."""
    from plot import plot_connectivity_graph_planning, plot_planning_curve

    counts = tuple(hap_counts)
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError('hap_counts must contain distinct positive fleet sizes')
    if not hnodes:
        raise ValueError('A reference HAP trajectory is required')
    if workers is None:
        workers = min(os.cpu_count() or 1, 4)
    if workers < 1:
        raise ValueError('workers must be positive')
    if run_mip:
        try:
            import pyscipopt  # noqa: F401
        except ImportError as exc:
            raise RuntimeError('Install PySCIPOpt to run the Figure 4 MIP curves.') from exc

    algorithms = ['greedy', 'kmeans', 'honeycomb', 'random_btl', 'random_avg']
    if run_mip:
        algorithms.extend(('mip_g1', 'mip_g2'))
    jobs = [(gnodes, hnodes[0], syst, count, algorithm, time_limit)
            for algorithm in algorithms for count in counts]
    root = Path(output_dir)
    result_dir = root / 'planning'
    result_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    live = result_dir / 'runs.csv'

    def save(result):
        row, _, _ = result
        pd.DataFrame([row]).to_csv(live, mode='a' if completed else 'w', header=not completed, index=False)
        completed.append(result)

    if workers == 1:
        for job in tqdm(jobs, desc='HAP flight planning', disable=not progress):
            save(_planning_case(*job))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            pending = [pool.submit(_planning_case, *job) for job in jobs]
            for future in tqdm(as_completed(pending), total=len(jobs), desc='HAP flight planning',
                               disable=not progress):
                save(future.result())
    results = pd.DataFrame(row for row, _, _ in completed).sort_values(['algorithm', 'hap_count'])
    results.to_csv(result_dir / 'runs.csv', index=False)
    trials = [dict(algorithm=row['algorithm'], hap_count=row['hap_count'], **trial)
              for row, records, _ in completed for trial in records]
    pd.DataFrame(trials).sort_values(['algorithm', 'hap_count', 'sample']).to_csv(
        result_dir / 'random_trials.csv', index=False)

    for field, label, limits, filename in (
        ('bottleneck_skr', 'Bottleneck SKR (bps)', (0.5, 4e3), 'planning_bottle.pdf'),
        ('average_skr', 'Average SKR (bps)', (4e2, 4e4), 'planning_avg.pdf'),
    ):
        values = results.pivot(index='hap_count', columns='algorithm', values=field).reindex(counts)
        plot_planning_curve(counts, values['kmeans'], values['greedy'], values['honeycomb'],
                            values.get('mip_g1'), values.get('mip_g2'), values['random_btl'],
                            values['random_avg'], ylabel=label, ylim=limits, filename=filename,
                            legend_loc='lower right', output_dir=root / 'figures', show=show)
    for _, _, planned in completed:
        if planned is not None:
            plot_connectivity_graph_planning(gnodes, planned, alg='grd',
                                             output_dir=root / 'figures', show=show)
            break
    return results
