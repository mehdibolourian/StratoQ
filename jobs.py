"""Independent experiment jobs, progress and persistence; no formulations here."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from random import Random
from copy import deepcopy
from time import monotonic
import struct

import numpy as np

from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR, sweep
from demands import evaluation_demands
from runs import announce, evaluation_cases, tqdm, write_rows, check_inputs

OFFLINE = CONFIG["offline"]
EVAL_COLUMNS = ("topology", "weather", "algorithm", "mean_kbps", "sample",
                "served_keys", "requested_keys", "stored_keys", "peak_stored_keys",
                "status", "objective_bound", "mip_gap", "solver_message", "input_sha256",
                "slots", "slot_seconds", "demand_count")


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


def case_line(rows, done, total, started, reused=False):
    """Exactly one durable line per completed or reused topology/weather/mean case."""
    row = rows[0]
    failed = any(r["served_keys"] is None or r["status"] not in
                 (("optimal", "gap_limit", "time_limit") if row["algorithm"] == "optimal" else ("optimal",))
                 for r in rows)
    served = [r["served_keys"] for r in rows if r["served_keys"] is not None]
    served_text = f"{np.mean(served):,.0f} bits ({np.mean(served)/1e9:.6f} Gb)" if served else "n/a"
    requested = row["requested_keys"]
    fraction = f"{np.mean(served)/requested:.2%}" if served and requested else "n/a"
    stored = [r["stored_keys"] for r in rows if r["stored_keys"] is not None]
    pool_text = f"{np.mean(stored):,.0f} bits" if stored else "n/a"
    spread = f" | range {min(served):,.0f}–{max(served):,.0f} bits" if len(served) > 1 else ""
    statuses = ",".join(sorted({r["status"] for r in rows}))
    gap = row.get("mip_gap")
    gap_text = f" | gap {gap:.3%}" if gap is not None else ""
    bound = row.get("objective_bound")
    bound_text = f" | bound {bound:,.0f} bits" if bound is not None and row["algorithm"] == "optimal" else ""
    diagnostic = f" | {rows[-1]['solver_message']}" if rows[-1].get("solver_message") else ""
    announce(f"[{done}/{total} {100*done/total:6.2f}%] {row['algorithm'].upper()} | T{row['topology']} | "
             f"{row['weather']} | mean {row['mean_kbps']:g} kb/s | {row['demand_count']} demands | "
             f"{row['slots']}×{row['slot_seconds']}s | served {served_text} | requested {requested:,.0f} bits | "
             f"served/requested {fraction} | final QKP {pool_text} | {len(rows)} sample(s){spread} | "
             f"{statuses}{gap_text}{bound_text}{diagnostic} | {'failed' if failed else 'reused' if reused else 'computed'} | elapsed {monotonic()-started:.1f}s")


def offline_case(job):
    """Compute one case using Archive-style algorithms. No file I/O in workers."""
    from problems.offline import offline, offline_scarq_policy, offline_mcrq_policy
    key, scenario, mean, algorithm, samples, seed, time_limit, mip_gap, scenario_hash = job
    topology, weather = key
    gss, haps, links, syst, active_links = scenario
    demands, digest, requested = evaluation_input(scenario, mean, seed, scenario_hash)
    active_demands = np.ones((len(demands), len(syst.T)), dtype=bool)
    rng = Random(seed)  # separate from demand noise; each case starts at the same seeded stream.
    rows = []
    options = dict(collect_solution=False)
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
            raise InterruptedError("Gurobi interrupted. Resume to retry this case.")
        if served is not None and (served < -1e-5 or served > requested + max(1e-4, 1e-7*requested)):
            raise RuntimeError("SEKRET returned service outside demand bounds.")
        rows.append(dict(topology=topology, weather=weather, algorithm=algorithm, mean_kbps=mean,
                         sample=sample, served_keys=served, requested_keys=requested, stored_keys=stored,
                         peak_stored_keys=peak, input_sha256=digest, slots=len(syst.T), slot_seconds=syst.THETA,
                         demand_count=len(demands), **meta))
        if served is None or meta["status"] not in (
            ("optimal", "gap_limit", "time_limit") if algorithm == "optimal" else ("optimal",)
        ):
            break
    return rows


def run_offline_experiments(scenarios, mean_demands=sweep("evaluation_sweep"), *, run_optimal=not OFFLINE["relax"],
                            run_scarq=True, run_mcrq=True, run_relaxed=OFFLINE["relax"], output_dir=RESULTS_DIR,
                            workers=OFFLINE["solver_workers"], mcr_samples=OFFLINE["mcr_samples"],
                            time_limit=OFFLINE["time_limit_seconds"], mip_gap=OFFLINE["mip_gap"],
                            seed=CONFIG["execution"]["seed"], progress=True, resume=True):
    """Sweep independent full-day cases. Each entire case is atomically saved."""
    algorithms = [name for name, enabled in (("optimal", run_optimal), ("relaxed", run_relaxed),
                  ("scarq", run_scarq), ("mcrq", run_mcrq)) if enabled]
    means = tuple(dict.fromkeys(map(float, mean_demands)))
    if not scenarios or not means or mcr_samples < 1 or not np.isfinite(means).all() or min(means) < 0:
        raise ValueError("Invalid scenario, demand grid or sample count.")
    scenario_hashes = {key: scenario_digest(scenario) for key, scenario in scenarios.items()}
    all_rows = []
    for algorithm in algorithms:
        started = monotonic()
        if progress:
            threads = OFFLINE["solver_threads"] if algorithm == "optimal" else OFFLINE["lp_threads"]
            announce(f"[{algorithm.upper()}] {workers} simultaneous Gurobi model(s), "
                     f"threads/model={threads or 'auto'} | "
                     f"{'Archive relaxed LP' if algorithm == 'relaxed' else 'integer MILP' if algorithm == 'optimal' else 'fixed-Z LP'}")
        samples = mcr_samples if algorithm == "mcrq" else 1
        file = Path(output_dir) / algorithm / "evaluation" / "runs.csv"
        expected = {(*key, mean): range(1, samples + 1) for key in scenarios for mean in means}
        if not resume:
            file.unlink(missing_ok=True)
        check_inputs(file.with_name("inputs.json"), {
            "algorithm": algorithm, "seed": seed, "samples": samples, "time_limit": time_limit,
            "mip_gap": mip_gap, "offline": {k: v for k, v in OFFLINE.items() if k != "solver_log"}, "demand": dict(CONFIG["demand"]),
            "scenarios": [(list(key), scenario_hashes[key]) for key in scenarios], "means": list(means),
        }, resume=resume)
        saved = evaluation_cases(file, EVAL_COLUMNS, algorithm, expected, resume=resume)
        rows = []
        for key, case in saved.items():
            scenario_key = key[:2]
            _, digest, requested = evaluation_input(scenarios[scenario_key], key[2], seed, scenario_hashes[scenario_key])
            if any(r["input_sha256"] != digest or r["requested_keys"] != requested for r in case):
                raise ValueError("Saved case inputs differ; use redo or a new output directory.")
            rows.extend(case)
        done = 0
        if progress:
            for case in saved.values():
                done += 1
                case_line(case, done, len(expected), started, reused=True)
        else:
            done = len(saved)
        jobs = ((key, scenario, mean, algorithm, samples, seed, time_limit, mip_gap, scenario_hashes[key])
                for key, scenario in scenarios.items() for mean in means if (*key, mean) not in saved)
        for case in ordered_jobs(offline_case, jobs, workers):
            # Failed solves are NOT completed results. Save diagnostics separately and
            # stop rather than running hundreds more cases without incumbents.
            valid_statuses = ("optimal", "gap_limit", "time_limit") if algorithm == "optimal" else ("optimal",)
            if len(case) != samples or any(r["served_keys"] is None or r["status"] not in valid_statuses for r in case):
                write_rows(file.with_name("failed_case.csv"), EVAL_COLUMNS, case)
                if progress:
                    case_line(case, done, len(expected), started)
                raise RuntimeError(
                    f"{algorithm} failed on T{case[-1]['topology']} / {case[-1]['weather']} / "
                    f"{case[-1]['mean_kbps']} kb/s: {case[-1]['solver_message']}. "
                    "Case not marked complete; inspect failed_case.csv, enable solver_log and resume."
                )
            rows.extend(case)
            write_rows(file, EVAL_COLUMNS, rows)  # one atomic checkpoint for all samples
            file.with_name("failed_case.csv").unlink(missing_ok=True)
            done += 1
            if progress:
                case_line(case, done, len(expected), started)
        all_rows.extend(rows)
    return sorted(all_rows, key=lambda r: (r["topology"], r["weather"], r["mean_kbps"], r["algorithm"], r["sample"]))


def frozen_evaluation_rows(agent, scenarios, mean_kbps, episode, seed):
    """No parallel threads sharing the model, RNG or Gurobi environment."""
    from problems.online import _run_episode
    for (topology, weather), scenario in scenarios.items():
        rng = np.random.default_rng(seed)
        active = np.ones(scenario.demand_count, dtype=bool)
        demands = evaluation_demands(scenario.gnodes, scenario.syst, mean_kbps, seed)
        _, metrics = _run_episode(agent, scenario, mean_kbps, active, rng, references=True, demands=demands)
        yield {"episode": episode, "topology": topology, "weather": weather, "mean_kbps": mean_kbps, **metrics}


def evaluate_stratoq(agent, scenarios, demand_means, *, output_dir=RESULTS_DIR / "stratoq" / "evaluation",
                     workers=DEFAULT_WORKERS, seed=CONFIG["execution"]["seed"], resume=True, progress=True):
    """Run the frozen policy serially on exactly the same demands as offline."""
    from problems.online import _Scenario, _run_episode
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
    if not resume:
        file.unlink(missing_ok=True)
    check_inputs(file.with_name("inputs.json"), {
        "seed": seed, "means": list(means), "demand": dict(CONFIG["demand"]),
        "encoder": agent.encoder.signature(), "policy": model_hash.hexdigest(),
        "scenarios": [(list(key), hashes[key]) for key in scenarios],
    }, resume=resume)
    expected = {(*key, mean): (1,) for key in scenarios for mean in means}
    saved = evaluation_cases(file, EVAL_COLUMNS, "stratoq", expected, resume=resume)
    rows, done, started = [], 0, monotonic()
    for key, case in saved.items():
        _, digest, requested = evaluation_input(scenarios[key[:2]], key[2], seed, hashes[key[:2]])
        if any(r["input_sha256"] != digest or r["requested_keys"] != requested for r in case):
            raise ValueError("Saved StratoQ case inputs differ.")
        rows.extend(case)
        done += 1
        if progress:
            case_line(case, done, len(expected), started, reused=True)
    for key, scenario in scenarios.items():
        prepared = _Scenario(scenario, agent.encoder)
        for mean in means:
            if (*key, mean) in saved:
                continue
            demands, digest, requested = evaluation_input(scenario, mean, seed, hashes[key])
            active = np.ones(prepared.demand_count, dtype=bool)
            _, metrics = _run_episode(agent, prepared, mean, active, np.random.default_rng(seed), demands=demands)
            if not np.isclose(metrics["requested_keys"], requested, rtol=1e-12):
                raise RuntimeError("StratoQ used different demand totals.")
            metrics["requested_keys"] = requested  # canonical sum for exact offline comparison
            row = dict(topology=key[0], weather=key[1], algorithm="stratoq", mean_kbps=mean, sample=1,
                       status="ok", objective_bound=None, mip_gap=None, solver_message=None,
                       input_sha256=digest, slots=prepared.steps, slot_seconds=prepared.slot_seconds,
                       demand_count=len(demands), **metrics)
            row = {field: row.get(field) for field in EVAL_COLUMNS}
            rows.append(row)
            write_rows(file, EVAL_COLUMNS, rows)
            done += 1
            if progress:
                case_line([row], done, len(expected), started)
    return rows


_PLANNING = CONFIG["planning"]

# Figure 4 fleet-size sweep


def planning_case(job):
    gnodes, template, syst, count, algorithm, time_limit = job
    from problems.planning import (placement_path_lower, placement_random, placement_greedy, placement_kmeans, placement_honeycomb)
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
    return row, solution.get('random_runs', [])


def run_planning_study(gnodes, hnodes, syst, *, hap_counts=range(_PLANNING["hap_count_min"], _PLANNING["hap_count_max"] + 1),
                       run_mip=_PLANNING["run_mip"],
                       output_dir=RESULTS_DIR, workers=DEFAULT_WORKERS, time_limit=_PLANNING["time_limit_seconds"], show=True, progress=True, resume=True):
    """Save fleet-size runs and make the three Figure 4 panels."""
    from plot import plot_connectivity_graph_planning, plot_planning_curve
    from problems.planning import _reference, _random_placement, _midpoints, _ORIGIN
    from mobility import tangent_to_latlon
    from problems.gurobi import gurobi_api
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
            raise InterruptedError("Gurobi interrupted. Rerun the cell to resume.")
        key = row["algorithm"], row["hap_count"]
        if records:
            trials[key] = [dict(algorithm=key[0], hap_count=key[1], **r) for r in records]
            write_rows(trial_file, trial_fields, trials[key], append=True)
        write_rows(live, fields, [row], append=True)
        completed[key] = row

    jobs = [(gnodes, hnodes[0], syst, count, algorithm, time_limit)
            for algorithm, count in cases if (algorithm, count) not in completed]
    if any(job[4].startswith("mip") for job in jobs):
        gurobi_api()
    snapshot()
    if progress:
        if run_mip:
            announce(f"[HAP flight planning] Gurobi | g1 and g2 | {len(syst.T)} slots of {syst.THETA:g} s | "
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
