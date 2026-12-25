"""Independent experiment jobs, progress and persistence; no formulations here."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from random import Random
from urllib.parse import quote
from copy import deepcopy
from time import monotonic
import struct

import numpy as np

from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR, sweep
from demands import evaluation_demands
from runs import announce, tqdm, write_rows, check_inputs
from reference_jobs import RECOVERY_KEYS, reference_sweep, successful
from problems.cplex_backend import solver_name

OFFLINE = CONFIG["offline"]
EVAL_COLUMNS = ("topology", "weather", "algorithm", "mean_kbps", "sample",
                "served_keys", "requested_keys", "stored_keys", "peak_stored_keys",
                "status", "objective_bound", "mip_gap", "solver_message", "input_sha256",
                "slots", "slot_seconds", "demand_count", "solver", "case_index")


def ordered_jobs(function, jobs, workers=1):
    """One level of optional process parallelism; parent commits in input order.

    Submit at most one batch of 'workers' independent jobs at a time. No
    process globals, progress queue, threads, nested pool or solver sharing.
    """
    if workers is None:
        workers = 1
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    if workers == 1:
        yield from map(function, jobs)
        return
    iterator = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        while batch := list(islice(iterator, workers)):
            yield from pool.map(function, batch)


def channel_samples(tasks, worker, workers, label, checkpoint=None, *, progress=True):
    """Resume an ordered prefix of channel samples; discard a torn final double."""
    values = []
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint.open("a+b") as stream:
            stream.seek(0)
            values = np.fromfile(stream, dtype="<f8").tolist()
            if len(values) > len(tasks) or not np.isfinite(values).all():
                raise ValueError(f"Invalid channel checkpoint {checkpoint}.")
            stream.truncate(len(values) * 8)
        if values and progress:
            announce(f"{label} | {len(values)}/{len(tasks)} points reused")
    with tqdm(total=len(tasks), initial=len(values), desc=label, unit="point", disable=not progress) as bar:
        for value in ordered_jobs(worker, tasks[len(values):], workers or 1):
            if not np.isfinite(value):
                raise ValueError("Channel calculation returned a nonfinite value.")
            if checkpoint is not None:
                with checkpoint.open("ab") as stream:
                    stream.write(struct.pack("<d", value))
            values.append(value)
            bar.update()
    return np.asarray(values)


def scenario_digest(scenario):
    """Hash actual topology, coordinates, capacities, mask and time grid."""
    gss, haps, links, syst, active = scenario
    h = sha256()
    def add(value):
        data = np.asarray(value, dtype="<f8")
        h.update(repr(data.shape).encode())
        h.update(data.tobytes())
    add([syst.THETA, *syst.T])
    for node in gss + haps:
        h.update(repr((node.tag, node.N_TX, node.N_RX)).encode())
        add(node.lg)
        add(node.la)
        if hasattr(node, "H"):
            add(node.H)
    for edge in links:
        h.update(repr((edge.n1.tag, edge.n2.tag)).encode())
        add(edge.K_MAX)
    add(active)
    return h.hexdigest()


def evaluation_input(scenario, mean, seed, scenario_hash=None):
    gss, _, _, syst, _ = scenario
    demands = evaluation_demands(gss, syst, mean, seed)
    rates = np.array([d.K_REQ for d in demands], dtype="<f8")
    h = sha256((scenario_hash or scenario_digest(scenario)).encode())
    h.update(rates.tobytes())
    return demands, h.hexdigest(), float(rates.sum() * syst.THETA)


def case_line(rows, done, total, started, reused=False, expected_samples=None):
    """Exactly one durable line per completed or reused topology/weather/mean case."""
    row = rows[0]
    failed = any(not successful(r) for r in rows) or (expected_samples is not None and len(rows) != expected_samples)
    served = [r["served_keys"] for r in rows if r["served_keys"] is not None]
    if failed and (expected_samples or len(rows)) > 1:
        served = []  # never report an incomplete MCR-Q average as a result
    served_text = f"{np.mean(served):,.0f} bits ({np.mean(served)/1e9:.6f} Gb)" if served else "n/a"
    requested = row["requested_keys"]
    fraction = f"{np.mean(served)/requested:.2%}" if served and requested else "n/a"
    stored = [r["stored_keys"] for r in rows if r["stored_keys"] is not None] if served else []
    pool_text = f"{np.mean(stored):,.0f} bits" if stored else "n/a"
    spread = f" | range {min(served):,.0f}–{max(served):,.0f} bits" if len(served) > 1 else ""
    sample_count = f"{len(rows)}/{expected_samples}" if expected_samples and len(rows) != expected_samples else str(len(rows))
    statuses = ",".join(sorted({r["status"] for r in rows}))
    gap = row.get("mip_gap")
    gap_text = f" | gap {gap:.3%}" if gap is not None else ""
    bound = row.get("objective_bound")
    bound_text = f" | bound {bound:,.0f} bits" if bound is not None and row["algorithm"] == "optimal" else ""
    diagnostic = f" | {rows[-1]['solver_message']}" if rows[-1].get("solver_message") else ""
    announce(f"[{done}/{total} {100*done/total:6.2f}%] {row['algorithm'].upper()} | T{row['topology']} | "
             f"{row['weather']} | {row.get('solver', 'gurobi').upper()} | mean {row['mean_kbps']:g} kb/s | {row['demand_count']} demands | "
             f"{row['slots']}×{row['slot_seconds']}s | served {served_text} | requested {requested:,.0f} bits | "
             f"served/requested {fraction} | final QKP {pool_text} | {sample_count} sample(s){spread} | "
             f"{statuses}{gap_text}{bound_text}{diagnostic} | {'failed' if failed else 'reused' if reused else 'computed'} | elapsed {monotonic()-started:.1f}s")


def offline_case(job):
    """Compute one case using Archive-style algorithms. No file I/O in workers."""
    from problems.offline import offline, offline_scarq_policy, offline_mcrq_policy
    key, scenario, mean, algorithm, samples, seed, time_limit, mip_gap, scenario_hash, *backend = job
    solver = solver_name(backend[0] if backend else OFFLINE["solver"])
    topology, weather = key
    gss, haps, links, syst, active_links = scenario
    demands, digest, requested = evaluation_input(scenario, mean, seed, scenario_hash)
    active_demands = np.ones((len(demands), len(syst.T)), dtype=bool)
    rng = Random(seed)  # separate from demand noise; each case starts at the same seeded stream.
    rows = []
    options = dict(collect_solution=False, solver=solver)
    for sample in range(1, samples + 1):
        if algorithm == "scarq":
            _, served, stored, peak, meta = offline_scarq_policy(
                gss, haps, links, demands, syst, active_demands, active_links, **options)
        elif algorithm == "mcrq":
            _, served, stored, peak, meta = offline_mcrq_policy(
                gss, haps, links, demands, syst, active_demands, active_links, rng=rng, **options)
        elif algorithm in ("optimal", "relaxed"):
            _, served, stored, peak, meta = offline(
                gss, haps, links, demands, True, 2, active_demands, active_links,
                syst=syst, relax=(algorithm == "relaxed"),
                time_limit=time_limit, mip_gap=mip_gap, **options)
        else:
            raise ValueError(f"Unknown algorithm {algorithm}")
        if meta["status"] == "interrupted":
            raise InterruptedError(f"{solver} interrupted. Resume to retry this case.")
        if served is not None and (served < -1e-5 or served > requested + max(1e-4, 1e-7*requested)):
            raise RuntimeError("SEKRET returned service outside demand bounds.")
        rows.append(dict(topology=topology, weather=weather, algorithm=algorithm, mean_kbps=mean,
                         sample=sample, served_keys=served, requested_keys=requested, stored_keys=stored,
                         peak_stored_keys=peak, input_sha256=digest, slots=len(syst.T), slot_seconds=syst.THETA,
                         demand_count=len(demands), solver=solver, **meta))
        if not successful(rows[-1]):
            break
    return rows


def run_offline_experiments(scenarios, mean_demands=sweep("evaluation_sweep"), *, run_optimal=not OFFLINE["relax"],
                            run_scarq=True, run_mcrq=True, run_relaxed=OFFLINE["relax"], output_dir=RESULTS_DIR,
                            workers=OFFLINE["solver_workers"], mcr_samples=OFFLINE["mcr_samples"],
                            time_limit=OFFLINE["time_limit_seconds"], mip_gap=OFFLINE["mip_gap"],
                            seed=CONFIG["execution"]["seed"], progress=True, resume=True,
                            failure_mode=OFFLINE["failure_mode"], retry_slot_minutes=OFFLINE["retry_slot_minutes"],
                            retry_scenario=None, solver=OFFLINE["solver"], case_range=None, overwrite=False):
    """Sweep independent full-day cases. Each entire case is atomically saved."""
    solver = solver_name(solver)
    algorithms = [name for name, enabled in (("optimal", run_optimal), ("relaxed", run_relaxed),
                  ("scarq", run_scarq), ("mcrq", run_mcrq)) if enabled]
    means = tuple(dict.fromkeys(map(float, mean_demands)))
    if not scenarios or not means or mcr_samples < 1 or not np.isfinite(means).all() or min(means) < 0:
        raise ValueError("Invalid scenario, demand grid or sample count.")
    scenario_hashes = {key: scenario_digest(scenario) for key, scenario in scenarios.items()}
    all_rows = []
    for algorithm in algorithms:
        case_workers = 1 if algorithm in ("optimal", "relaxed") or failure_mode == "larger_slots" else workers
        if progress:
            threads = OFFLINE["solver_threads"] if algorithm == "optimal" else OFFLINE["lp_threads"]
            announce(f"[{algorithm.upper()}] {case_workers} simultaneous {solver.upper()} model(s), "
                     f"threads/model={threads or 'auto'} | "
                     f"{'Archive relaxed LP' if algorithm == 'relaxed' else 'integer MILP' if algorithm == 'optimal' else 'fixed-Z LP'}")
        samples = mcr_samples if algorithm == "mcrq" else 1
        file = Path(output_dir) / algorithm / "evaluation" / "runs.csv"
        if not resume and (case_range is not None or overwrite):
            raise ValueError("Range updates require resume=True; use overwrite=True to replace selected cases.")
        if not resume:
            file.unlink(missing_ok=True)
        check_inputs(file.with_name("inputs.json"), {
            "algorithm": algorithm, "seed": seed, "samples": samples, "time_limit": time_limit,
            "mip_gap": mip_gap, "offline": {k: v for k, v in OFFLINE.items() if k not in ("solver_log", "solver", *RECOVERY_KEYS)}, "demand": dict(CONFIG["demand"]),
            "scenarios": [(list(key), scenario_hashes[key]) for key in scenarios], "means": list(means),
        }, resume=resume)
        all_rows.extend(reference_sweep(
            scenarios, means, algorithm, file, seed=seed, time_limit=time_limit, mip_gap=mip_gap,
            scenario_hashes=scenario_hashes, progress=progress, resume=resume,
            retry_scenario=retry_scenario, failure_mode=failure_mode, retry_slot_minutes=retry_slot_minutes,
            solver=solver, case_range=case_range, overwrite=overwrite, samples=samples,
            workers=case_workers,
        ))
    return sorted(all_rows, key=lambda r: (r["topology"], r["weather"], r["mean_kbps"], r["algorithm"], r["sample"]))


def frozen_evaluation_rows(agent, scenarios, mean_kbps, episode, seed, *, solver=OFFLINE["solver"], output_dir=None):
    """No parallel threads sharing the model, RNG or Gurobi environment."""
    from problems.online import _run_episode
    for (topology, weather), scenario in scenarios.items():
        rng = np.random.default_rng(seed)
        active = np.ones(scenario.demand_count, dtype=bool)
        demands = evaluation_demands(scenario.gnodes, scenario.syst, mean_kbps, seed)
        filename = f"slots/frozen/ep_{episode:06d}_T{topology}_{quote(weather, safe='')}_{float(mean_kbps)}kbps.csv"
        _, metrics = _run_episode(agent, scenario, mean_kbps, active, rng, references=True,
                                  demands=demands, solver=solver, reference_seed=seed,
                                  samples=OFFLINE["mcr_samples"], output_dir=output_dir, slot_file=filename)
        yield {"episode": episode, "topology": topology, "weather": weather, "mean_kbps": mean_kbps, **metrics}


def evaluate_stratoq(agent, scenarios, demand_means, *, output_dir=RESULTS_DIR / "stratoq" / "evaluation",
                     workers=DEFAULT_WORKERS, seed=CONFIG["execution"]["seed"], resume=True, progress=True,
                     solver=OFFLINE["solver"], case_range=None, overwrite=False,
                     failure_mode=OFFLINE["failure_mode"], retry_slot_minutes=OFFLINE["retry_slot_minutes"],
                     retry_scenario=None):
    """Run the frozen policy serially on exactly the same demands as offline."""
    from problems.online import _Scenario, _run_episode
    from problems.solver_status import OnlineSolveFailure
    solver = solver_name(solver)
    agent.model.eval()
    means = tuple(dict.fromkeys(map(float, demand_means)))
    if not scenarios or not means or not np.isfinite(means).all() or min(means) < 0:
        raise ValueError("Evaluation requires valid scenarios and mean demands.")
    hashes = {key: scenario_digest(scenario) for key, scenario in scenarios.items()}
    model_hash = sha256()
    for key, tensor in agent.model.state_dict().items():
        model_hash.update(key.encode())
        model_hash.update(tensor.detach().cpu().numpy().tobytes())
    file = Path(output_dir) / "runs.csv"
    if not resume and (case_range is not None or overwrite):
        raise ValueError("Range updates require resume=True.")
    if not resume:
        file.unlink(missing_ok=True)
    check_inputs(file.with_name("inputs.json"), {
        "seed": seed, "means": list(means), "demand": dict(CONFIG["demand"]),
        "encoder": agent.encoder.signature(), "policy": model_hash.hexdigest(),
        "scenarios": [(list(key), hashes[key]) for key in scenarios],
    }, resume=resume)
    prepared_key, prepared = None, None

    def policy_case(job):
        nonlocal prepared_key, prepared
        key, scenario, mean, algorithm, _, seed, time_limit, _, scenario_hash, solver = job
        if prepared_key != (key, scenario_hash):
            prepared = _Scenario(scenario, agent.encoder)
            prepared_key = (key, scenario_hash)
        demands, digest, requested = evaluation_input(scenario, mean, seed, scenario_hash)
        active = np.ones(prepared.demand_count, dtype=bool)
        try:
            _, metrics = _run_episode(agent, prepared, mean, active, np.random.default_rng(seed),
                                      demands=demands, solver=solver, time_limit=time_limit)
            if not np.isclose(metrics["requested_keys"], requested, rtol=1e-12):
                raise RuntimeError("StratoQ used different demand totals.")
            status, message = "ok", None
        except OnlineSolveFailure as exc:
            metrics = {}
            status, message = exc.status, str(exc)
        metrics["requested_keys"] = requested
        row = dict(topology=key[0], weather=key[1], algorithm=algorithm, mean_kbps=mean, sample=1,
                   status=status, objective_bound=None, mip_gap=None, solver_message=message,
                   input_sha256=digest, slots=prepared.steps, slot_seconds=prepared.slot_seconds,
                   demand_count=len(demands), solver=solver, **metrics)
        return [{field: row.get(field) for field in EVAL_COLUMNS}]

    return reference_sweep(
        scenarios, means, "stratoq", file, seed=seed, time_limit=OFFLINE["lp_time_limit_seconds"],
        mip_gap=None, scenario_hashes=hashes, progress=progress, resume=resume,
        retry_scenario=retry_scenario, failure_mode=failure_mode, retry_slot_minutes=retry_slot_minutes,
        solver=solver, case_range=case_range, overwrite=overwrite, case_runner=policy_case,
    )


_PLANNING = CONFIG["planning"]

# Figure 4 fleet-size sweep


def planning_case(job):
    gnodes, template, syst, count, algorithm, time_limit, *backend = job
    solver = backend[0] if backend else OFFLINE["solver"]
    from problems.planning import (placement_path_lower, placement_random, placement_greedy, placement_kmeans, placement_honeycomb)
    haps = [deepcopy(template) for _ in range(count)]
    if algorithm.startswith('mip'):
        prob = 'btl' if algorithm == 'mip_g1' else 'avg'
        result = placement_path_lower(gnodes, haps, [], prob, syst=syst, time_limit=time_limit, solver=solver)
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
    return row, solution.get('random_runs', [])


def run_planning_study(gnodes, hnodes, syst, *, hap_counts=range(_PLANNING["hap_count_min"], _PLANNING["hap_count_max"] + 1),
                       run_mip=_PLANNING["run_mip"],
                       output_dir=RESULTS_DIR, workers=DEFAULT_WORKERS, time_limit=_PLANNING["time_limit_seconds"], show=True, progress=True, resume=True, solver=OFFLINE["solver"]):
    """Save fleet-size runs and make the three Figure 4 panels."""
    from plot import plot_connectivity_graph_planning, plot_planning_curve
    from problems.planning import _reference, _random_placement, _midpoints, _ORIGIN
    from mobility import tangent_to_latlon
    solver = solver_name(solver)
    from runs import read_rows
    import pandas as pd

    counts = tuple(hap_counts)
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError('hap_counts must contain distinct positive fleet sizes')
    if not hnodes:
        raise ValueError('A reference HAP trajectory is required')
    if workers is None:
        workers = 1
    if workers < 1:
        raise ValueError('workers must be positive')
    algorithms = ['greedy', 'kmeans', 'honeycomb', 'random_btl', 'random_avg']
    if run_mip:
        algorithms.extend(('mip_g1', 'mip_g2'))
    root = Path(output_dir)
    live = root / "planning" / "runs.csv"
    trial_file = live.with_name("random_trials.csv")
    fields = ("algorithm", "hap_count", "bottleneck_skr", "average_skr", "status", "mip_gap")
    trial_fields = ("algorithm", "hap_count", "sample", "dist_bottle", "dist_avg")
    cases = [(algorithm, count) for algorithm in algorithms for count in counts]
    completed, trials = {}, {}
    reference = _reference(gnodes, hnodes, syst)
    if resume:
        for row in read_rows(live, fields):
            key = row["algorithm"], row["hap_count"]
            if key in cases:
                completed[key] = row
        for row in read_rows(trial_file, trial_fields):
            key = row["algorithm"], row["hap_count"]
            if key in completed:
                trials.setdefault(key, []).append(row)
        # Older runs saved the random trial details only after the full sweep.
        for algorithm, count in completed:
            if algorithm.startswith("random"):
                key = algorithm, count
                n = _PLANNING["random_trials"]
                if sorted(r["sample"] for r in trials.get(key, [])) != list(range(1, n + 1)):
                    _, _, records = _random_placement(reference, count, algorithm.split("_")[1], n,
                                                      _PLANNING["placement_seed"], _PLANNING["margin_km"])
                    trials[key] = [dict(algorithm=algorithm, hap_count=count, **r) for r in records]

    def snapshot():
        write_rows(live, fields, (completed[key] for key in sorted(completed)))
        write_rows(trial_file, trial_fields, (r for key in sorted(trials) for r in trials[key]))

    def save(result):
        row, records = result
        if row["status"] == "interrupted":
            raise InterruptedError(f"{solver} interrupted. Rerun the cell to resume.")
        key = row["algorithm"], row["hap_count"]
        if records:
            trials[key] = [dict(algorithm=key[0], hap_count=key[1], **r) for r in records]
            write_rows(trial_file, trial_fields, trials[key], append=True)
        write_rows(live, fields, [row], append=True)
        completed[key] = row

    jobs = [(gnodes, hnodes[0], syst, count, algorithm, time_limit, solver)
            for algorithm, count in cases if (algorithm, count) not in completed]
    snapshot()
    if progress:
        if run_mip:
            announce(f"[HAP flight planning] {solver.upper()} | g1 and g2 | {len(syst.T)} slots of {syst.THETA:g} s | "
                     f"time limit {time_limit} s | MIP gap {_PLANNING['mip_gap']:g}")
        announce(f"[HAP flight planning] {len(completed)}/{len(cases)} cases reused")
    with tqdm(total=len(cases), initial=len(completed), desc='HAP flight planning', disable=not progress) as bar:
        for result in ordered_jobs(planning_case, jobs, workers):
            save(result)
            bar.update()
    snapshot()
    results = pd.DataFrame(completed.values()).sort_values(["algorithm", "hap_count"])

    for field, label, limits, filename in (
        ('bottleneck_skr', 'Bottleneck SKR (bps)', (0.5, 4e3), 'planning_bottle.pdf'),
        ('average_skr', 'Average SKR (bps)', (4e2, 4e4), 'planning_avg.pdf'),
    ):
        values = results.pivot(index='hap_count', columns='algorithm', values=field).reindex(counts)
        plot_planning_curve(counts, values['kmeans'], values['greedy'], values['honeycomb'],
                            values.get('mip_g1'), values.get('mip_g2'), values['random_btl'],
                            values['random_avg'], ylabel=label, ylim=limits, filename=filename,
                            legend_loc='lower right', output_dir=root / 'figures', show=show)
    count = _PLANNING["map_hap_count"]
    if count in counts:
        # Recover the greedy map directly from Algorithm 1, including on resume.
        planned = [deepcopy(hnodes[0]) for _ in range(count)]
        for node, center in zip(planned, _midpoints(reference[0], count)):
            for slot, (x, y) in zip(reference[3], center + reference[1]):
                node.lg[slot], node.la[slot] = tangent_to_latlon(x, y, *_ORIGIN)
        plot_connectivity_graph_planning(gnodes, planned, alg='grd', output_dir=root / 'figures', show=show)
    return results
