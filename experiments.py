"""Notebook entry points for the paper's simulations."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copytree
import tomllib

import numpy as np
import pandas as pd

from config import CONFIG, sweep
from mobility import station_keeping_trajectory
from plot import (
    plot_all_zenith_figures, plot_demand_profiles, plot_flight_test, plot_qkp_analysis,
    plot_real_trajectory, plot_slot_granularity, plot_stratoq_evaluation, plot_training_rewards,
    plot_training_trajectories, plot_frozen_validation,
)
from problems.offline import OFFLINE_LABELS
from jobs import run_offline_experiments, evaluate_stratoq, run_planning_study, case_line, EVAL_COLUMNS
from problems.online import load_stratoq, train_stratoq
from runs import announce, saved_run, simulation_run, read_rows, atomic_output
from reference_jobs import RECOVERY_KEYS
from problems.cplex_backend import solver_name
from setup import (
    RESULTS, TOPOLOGIES, TRAINING_DATES, WEATHER_SCENARIOS, generate_training_trajectories,
    init_setup_real_online_weather, init_setup_real_planning, init_setup_training_online,
    make_system,
)

from qkp import demand_envelopes, run_qkp_analysis

_EXECUTION = CONFIG["execution"]
_WORKERS = _EXECUTION["workers"]
_TRAIN_STAGE = _EXECUTION["training_stage"]
_CHECKPOINT = _EXECUTION["evaluation_checkpoint"]
_SEED = _EXECUTION["seed"]
_SHOW = _EXECUTION["show_figures"]
_SLOTS = CONFIG["network"]["slots"] or None
_ALGORITHMS = ("optimal", "relaxed", "scarq", "mcrq", "stratoq")


def _mode(simulation, selection=None):
    selection = CONFIG["simulations"][simulation] if selection is None else selection
    if isinstance(selection, bool):
        return _EXECUTION["mode"] if selection else "skip"
    if selection not in ("redo", "read", "resume", "skip"):
        raise ValueError(f"Invalid mode for {simulation}: {selection!r}")
    return selection


def _run(root, name, selection, parameters, simulate):
    mode = _mode(name, selection)
    if mode == "skip":
        return None
    with simulation_run(root, name, mode, overrides=parameters) as (directory, writable):
        if writable:
            simulate(directory)
    return saved_run(root, name)


def run_channel_figures(*, modes=None, root=RESULTS, workers=_WORKERS, show=_SHOW,
                        zenith_options=None, trajectory_options=None,
                        flight_test_csv=CONFIG["mobility"]["flight_test_csv"]):
    """Run or load the zenith, measured trajectory and optional flight-test studies."""
    modes = modes or {}
    output = {}
    for name, plotter, options in (
        ("zenith", plot_all_zenith_figures, zenith_options),
        ("real_trajectory", plot_real_trajectory, trajectory_options),
    ):
        options = {"workers": workers, "show": show, **(options or {})}

        def simulate(directory):
            plotter(output_dir=directory / "figures", data_dir=directory, **options)

        output[name] = _run(root, name, modes.get(name), options, simulate)
    if flight_test_csv and "flight_test" not in modes:
        modes = {**modes, "flight_test": True}
    output["flight_test"] = _run(
        root, "flight_test", modes.get("flight_test"), {"csv": flight_test_csv},
        lambda directory: plot_flight_test(
            flight_test_csv, output_dir=directory / "figures", show=show,
        ),
    )
    return output


def run_flight_planning(*, mode=None, root=RESULTS, slots=_SLOTS, workers=_WORKERS,
                        show=_SHOW, solver=CONFIG["offline"]["solver"], **overrides):
    """Run or load flight planning and its saved figures."""
    options = dict(workers=workers, show=show, solver=solver_name(solver), **overrides)

    def simulate(directory):
        stations, platforms, syst = init_setup_real_planning(make_system(slots=slots))
        run_planning_study(stations, platforms, syst, output_dir=directory, **options)

    return {"planning": _run(root, "planning", mode, dict(slots=slots, **options), simulate)}


def run_qkp_studies(*, modes=None, root=RESULTS, workers=_WORKERS, seed=_SEED,
                    show=_SHOW, solver=CONFIG["offline"]["solver"], **overrides):
    """Run or load demand profiles, slot granularity and QKP storage."""
    modes = modes or {}

    def demand_profiles(directory):
        hours, envelopes = demand_envelopes(seed=seed, checkpoint=directory / "demand_profiles.csv")
        plot_demand_profiles(hours, envelopes, output_dir=directory / "figures", show=show)

    def slot_granularity(directory):
        plot_slot_granularity(output_dir=directory / "figures", show=show, data_dir=directory)

    def qkp(directory):
        runs = run_qkp_analysis(results_dir=directory, workers=workers, seed=seed, solver=solver_name(solver), **overrides)
        plot_qkp_analysis(runs, output_dir=directory / "figures", show=show)

    return {
        name: _run(root, name, modes.get(name), parameters, simulate)
        for name, parameters, simulate in (
            ("demand_profiles", {"seed": seed}, demand_profiles),
            ("slot_granularity", {}, slot_granularity),
            ("qkp", dict(seed=seed, workers=workers, solver=solver, **overrides), qkp),
        )
    }


def _run_stratoq_stage(root, name, mode, label, parameters, simulate):
    if mode in ("read", "skip"):
        announce(f"{label} {'Reading saved results' if mode == 'read' else 'Skipped'}")
    return {name: _run(root, name, mode, parameters, simulate)}


def run_training_trajectories(*, mode=None, root=RESULTS, dates=TRAINING_DATES, slots=_SLOTS, show=_SHOW):
    """Generate and plot the shared ERA5 reference trajectories for Figure 10a."""
    name = "training_trajectories"
    mode = _mode(name, mode)
    dates = tuple(dict.fromkeys(dates))

    def simulate(directory):
        announce(f"[Training trajectories] ERA5 station-keeping | {', '.join(dates)}")
        traces = generate_training_trajectories(
            dates=dates, results_dir=directory, syst=make_system(slots=slots),
            output_file=directory / "trajectories.npz",
        )
        announce("[Training trajectories] Plotting Figure 10a")
        plot_training_trajectories(traces, output_dir=directory / "figures", show=show)

    return _run_stratoq_stage(root, name, mode, "[Training trajectories]", dict(dates=dates, slots=slots), simulate)


def run_stratoq_training(*, mode=None, root=RESULTS, topologies=TOPOLOGIES, slots=_SLOTS,
                         training_stage=_TRAIN_STAGE, continue_from=_EXECUTION["continue_from"],
                         workers=_WORKERS, seed=_SEED, show=_SHOW, training_options=None,
                         run_ablation=CONFIG["training"]["run_ablation"], solver=CONFIG["offline"]["solver"]):
    """Train on the saved references and plot Figure 10b."""
    name = training_stage
    mode = _mode("training", mode)
    for stage in (name, continue_from or name):
        if not stage or Path(stage).name != stage or stage in (".", ".."):
            raise ValueError("Use single directory names for training_stage and continue_from.")
    parent = model_dir = None
    label = "[StratoQ training]"
    topologies = tuple(topologies)
    training_options = dict(training_options or {})
    settings = dict(topologies=topologies, slots=slots, seed=seed, run_ablation=run_ablation, solver=solver_name(solver), **training_options)
    if mode in ("redo", "resume"):
        if continue_from:
            if continue_from == name or run_ablation:
                raise ValueError("Continue in a separate stage with run_ablation=false. Use continue_from='' for a fresh run.")
            parent = saved_run(root, continue_from)
            model_dir = parent / "stratoq" / "training"
            settings.update(parent_stage=continue_from, parent_run=parent.name,
                            checkpoint_sha256=sha256((model_dir / "checkpoint.pt").read_bytes()).hexdigest(),
                            best_sha256=sha256((model_dir / "best.pt").read_bytes()).hexdigest())
        source = saved_run(root, "training_trajectories")
        saved_config = tomllib.loads((source / "config.toml").read_text(encoding="utf-8"))
        syst = make_system(slots=slots)
        if saved_config["network"]["slot_seconds"] != syst.THETA:
            raise ValueError("Saved trajectories use a different slot duration. Rerun the trajectory cell.")
        archive = (source / "trajectories.npz").read_bytes()
        settings["trajectory_sha256"] = sha256(archive).hexdigest()

    def simulate(directory):
        with np.load(BytesIO(archive), allow_pickle=False) as data:
            traces = dict(data.items())
        if not traces or any(trace.shape != (3, len(syst.T)) for trace in traces.values()):
            raise ValueError("Saved trajectories use a different horizon. Rerun the trajectory cell with the training slots.")
        announce(f"{label} ERA5 station-keeping | {len(WEATHER_SCENARIOS)} weather cases | {', '.join(traces)}")
        training_dir = directory / "stratoq" / "training"
        training_dir.mkdir(parents=True, exist_ok=True)
        with atomic_output(training_dir / "trajectories.npz") as file:
            file.write(archive)
        if parent and not (training_dir / "checkpoint.pt").exists():
            cached = parent / "cache" / "channel"
            if cached.is_dir():
                copytree(cached, directory / "cache" / "channel", dirs_exist_ok=True)
        topology_label = ", ".join(f"T{topology}" for topology in topologies)
        announce(f"[Training channels] {topology_label} | Shifting each date's reference to every HAP")
        training, _ = init_setup_training_online(
            trajectories=traces, topologies=topologies, results_dir=directory,
            workers=workers, seed=seed, syst=syst,
        )
        validation = CONFIG["training"]
        selected = validation["frozen_topologies"] or topologies
        if not set(selected).issubset(topologies):
            raise ValueError("Choose a subset of the training topologies.")
        frozen_seed = training_options.get("evaluation_seed", validation["frozen_seed"])
        if frozen_seed == -1:
            frozen_seed = seed
        date = validation["frozen_wind_date"]
        lon, lat, altitude = validation["frozen_origin"]
        source_name = f"ERA5 {date} from ({lon}, {lat}, {altitude})"
        trace = station_keeping_trajectory(
            date, syst, longitude=lon, latitude=lat, initial_altitude=altitude,
            cache_dir=directory / "cache" / "era5", progress=True,
        )
        with atomic_output(training_dir / "validation_trajectory.npz") as file:
            np.savez_compressed(file, **{date: trace})
        validation_cases, _ = init_setup_training_online(
            trajectories={date: trace}, topologies=selected, results_dir=directory, workers=workers,
            seed=frozen_seed, syst=syst, purpose="validation",
        )
        frozen = {(t, weather): case for (t, _, weather), case in validation_cases.items()}
        ablation_dir = training_dir.with_name("training_no_curriculum")
        fit = dict(evaluation_scenarios=frozen, evaluation_source=source_name,
                   seed=seed, workers=workers, solver=solver, **training_options)
        fit["evaluation_seed"] = frozen_seed
        reward_plot = dict(output_dir=directory / "figures", show=show, episode_slots=len(syst.T))
        rewards = training_dir / "episodes.csv"
        train_stratoq(training, output_dir=training_dir, curriculum=True,
                      parent_dir=model_dir, **fit)
        announce("[StratoQ training | Curriculum] Plotting average episode rewards")
        plot_training_rewards(rewards, filename="learning_curriculum.pdf" if run_ablation else "learning.pdf",
                              **reward_plot)
        if run_ablation:
            train_stratoq(training, output_dir=ablation_dir, curriculum=False, **fit)
            announce("[StratoQ training | Ablation] Plotting both average reward curves (Fig. 10b)")
            plot_training_rewards(rewards, no_curriculum=ablation_dir / "episodes.csv", **reward_plot)
        else:
            announce("[StratoQ training | No curriculum] Skipped")
        plot_frozen_validation(training_dir / "frozen_summary.csv",
                               no_curriculum=ablation_dir / "frozen_summary.csv" if run_ablation else None,
                               output_dir=directory / "figures", show=show)

    return _run_stratoq_stage(root, name, mode, label, settings, simulate)


def _evaluation_label(algorithm):
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"Unknown Figure 11 algorithm {algorithm!r}. Choose from {', '.join(_ALGORITHMS)}.")
    return OFFLINE_LABELS.get(algorithm, "StratoQ")


def _policy_stage(training_stage, checkpoint):
    if not training_stage or Path(training_stage).name != training_stage or training_stage in (".", ".."):
        raise ValueError("training_stage must be a single directory name.")
    if checkpoint not in ("best", "latest") and not (type(checkpoint) is int and checkpoint >= 0):
        raise ValueError("Choose 'best', 'latest' or a retained episode number.")
    if training_stage == "training" and checkpoint == "latest":
        return "stratoq"  # original archived evaluation
    return f"stratoq_{training_stage}_{checkpoint}"


def run_stratoq_evaluation(algorithm, *, mode=None, root=RESULTS, topologies=TOPOLOGIES,
                            training_stage=_TRAIN_STAGE, checkpoint=_CHECKPOINT,
                            weather=WEATHER_SCENARIOS, mean_demands=None, slots=_SLOTS,
                            workers=_WORKERS, seed=_SEED, show=_SHOW, offline_options=None,
                            solver=CONFIG["offline"]["solver"], case_range=None, overwrite=False,
                            result_name=None, channel_cache=None, failure_mode=None, retry_slot_minutes=None):
    """Evaluate one algorithm, or read its saved Figure 11 results."""
    # The single reference cell selects the actual formulation using config.
    # Keep relaxed and MILP output directories distinct; never label relaxation optimal.
    mode = _mode("optimal" if algorithm == "relaxed" else algorithm, mode)
    if algorithm == "optimal" and CONFIG["offline"]["relax"]:
        algorithm = "relaxed"
    label = f"[{_evaluation_label(algorithm)}]"
    solver = solver_name(solver)
    stage = _policy_stage(training_stage, checkpoint) if algorithm == "stratoq" else algorithm
    stage = result_name or stage
    if Path(stage).name != stage or stage in (".", ".."):
        raise ValueError("result_name must be a single directory name.")
    if mode in ("redo", "read") and (case_range is not None or overwrite):
        raise ValueError("Use mode='resume' for case_range or overwrite updates.")
    root = Path(root)
    topologies, weather = tuple(topologies), tuple(weather)
    means = sweep("evaluation_sweep") if mean_demands is None else tuple(mean_demands)
    offline_options = dict(offline_options or {})
    if any(k in offline_options for k in ("solver", "case_range", "overwrite", "resume")):
        raise ValueError("Pass solver, case_range, overwrite as named evaluation arguments.")
    recovery_policy = {
        key: offline_options.pop(key, CONFIG["offline"][key]) for key in RECOVERY_KEYS
    }
    if failure_mode is not None:
        recovery_policy["failure_mode"] = failure_mode
    if retry_slot_minutes is not None:
        recovery_policy["retry_slot_minutes"] = retry_slot_minutes
    recovery_policy["retry_slot_minutes"] = list(recovery_policy["retry_slot_minutes"])
    settings = dict(topologies=topologies, weather=weather, slots=slots, seed=seed, mean_demands=means)
    if algorithm != "stratoq":
        settings.update(offline_options)
        settings["reference_mode"] = algorithm
    elif mode in ("resume", "redo"):
        training = saved_run(root, training_stage)
        policy_dir = training / "stratoq" / "training"
        policy_file = (policy_dir / "top" / f"ep_{checkpoint:06d}.pt" if type(checkpoint) is int
                       else policy_dir / ("best.pt" if checkpoint == "best" else "checkpoint.pt"))
        settings.update(training_run=training.name, training_stage=training_stage, checkpoint=checkpoint,
                        policy_sha256=sha256(policy_file.read_bytes()).hexdigest())

    def simulate(directory):
        syst = make_system(slots=slots)
        topology_label = f"Topologies {', '.join(map(str, topologies))}"
        announce(f"{label} Fig. 11 | Real HAP trajectory (Fig. 3a) | {topology_label}")
        announce(f"{label} {len(syst.T)} × {syst.THETA / 60:g} min slots | {len(means)} mean SKR demands "
                 f"per topology and atmospheric condition")
        announce(f"{label} {', '.join(weather)}")
        announce(f"{label} solver={solver.upper()} | cases={case_range or 'all'} | overwrite={overwrite} | failure={recovery_policy['failure_mode']}")
        if algorithm == "stratoq":
            agent = load_stratoq(policy_dir, best=checkpoint == "best",
                                 episode=checkpoint if type(checkpoint) is int else None)
        channel_dir = (Path(channel_cache) if channel_cache is not None else
                       root / "evaluation_channels" if _EXECUTION["reuse_evaluation_channels"] else directory)
        scenarios = init_setup_real_online_weather(
            topologies, weather, results_dir=channel_dir, workers=workers, seed=seed, syst=syst,
        )
        def retry_scenario(key, seconds, horizon):
            return init_setup_real_online_weather(
                [key[0]], [key[1]], syst=make_system(seconds, slots=horizon // seconds),
                results_dir=channel_dir / f"retry_{seconds}s", workers=workers, seed=seed,
                stage=f"Retry channels {seconds}s",
            )[key]

        options = dict(solver=solver, case_range=case_range, overwrite=overwrite,
                       retry_scenario=retry_scenario, **recovery_policy)
        if algorithm == "stratoq":
            rows = evaluate_stratoq(agent, scenarios, means, workers=workers, seed=seed,
                                    output_dir=directory / algorithm / "evaluation", **options)
        else:
            flags = {f"run_{name}": name == algorithm for name in _ALGORITHMS[:-1]}
            rows = run_offline_experiments(scenarios, means, output_dir=directory, seed=seed,
                                           **{**offline_options, **flags, **options})
        completed = {(r["topology"], r["weather"], r["mean_kbps"]) for r in rows}
        total = len(scenarios) * len(set(means))
        announce(f"{label} Saved original-grid records: {len(completed)}/{total}")
        if len(completed) != total:
            announce(f"{label} Partial sweep saved; figures will be generated once the full grid has been attempted.")
            return
        announce(f"{label} Plotting served keys")
        report = directory / algorithm / "evaluation" / "reference_report.csv"
        figures = plot_stratoq_evaluation(rows, output_dir=directory / "figures", show=show,
                                          include_mip_incumbents=algorithm == "optimal",
                                          recovery_rows=pd.read_csv(report) if report.is_file() else None)
        if not figures:
            announce(f"{label} No served-key results to plot. See runs.csv for run status.")

    if mode == "skip":
        return {algorithm: None}
    with simulation_run(root, stage, mode, overrides=settings, recovery_policy=recovery_policy,
                        merge_evaluation=True) as (directory, writable):
        if writable:
            simulate(directory)
        else:
            from time import monotonic
            started = monotonic()
            groups = {}
            for row in read_rows(directory / algorithm / "evaluation" / "runs.csv", EVAL_COLUMNS):
                key = row["topology"], row["weather"], row["mean_kbps"]
                groups.setdefault(key, []).append(row)
            receipt_file = directory / algorithm / "evaluation" / "inputs.json"
            if receipt_file.exists():
                receipt = json.loads(receipt_file.read_text(encoding="utf-8"))["inputs"]
                grid = [(*key, float(mean)) for key, _ in receipt["scenarios"] for mean in receipt["means"]]
                indexes = {key: index for index, key in enumerate(grid, 1)}
            else:
                indexes = {key: index for index, key in enumerate(groups, 1)}
            for key, rows in groups.items():
                case_line(rows, indexes[key], len(indexes), started, reused=True)
            report = directory / algorithm / "evaluation" / "reference_report.log"
            if report.is_file():
                announce(report.read_text(encoding="utf-8").split("\n\n", 1)[0] + f"\nFull case table: {report}")
    return {algorithm: saved_run(root, stage)}


run_held_out_evaluation = run_stratoq_evaluation


def _evaluation_settings(directory):
    config = tomllib.loads((directory / "config.toml").read_text(encoding="utf-8"))
    overrides = json.loads((directory / "run.json").read_text(encoding="utf-8"))["overrides"]
    network = dict(config["network"])
    configured_slots = network.pop("slots")
    slots = overrides.get("slots", configured_slots) or network["horizon_seconds"] // network["slot_seconds"]
    mobility = config["mobility"]
    return (overrides.get("seed", config["execution"]["seed"]), slots, network,
            config["demand"], config["channel"], mobility["flight_trace"], mobility["weather_bounds"])


def run_stratoq_comparison(*, algorithms=None, mode=None, root=RESULTS, show=_SHOW, result_names=None, baseline_root=None,
                           training_stage=_TRAIN_STAGE, checkpoint=_CHECKPOINT):
    """Plot Figure 11 from completed algorithm CSVs."""
    result_names = dict(result_names or {})
    result_names.setdefault("stratoq", _policy_stage(training_stage, checkpoint))
    policy = result_names["stratoq"]
    if not policy or Path(policy).name != policy or policy in (".", ".."):
        raise ValueError("Use a single directory name for the StratoQ results.")
    name = "comparison" if policy == "stratoq" else f"comparison_{policy}"
    label = "[Comparison]"
    mode = _mode("comparison", mode)
    sources = {}
    if mode in ("redo", "resume"):
        if algorithms is None:
            algorithms = [a for a in ("optimal", "scarq", "mcrq", "stratoq") if _mode(a) != "skip"]
            algorithms = ["relaxed" if a == "optimal" and CONFIG["offline"]["relax"] else a for a in algorithms]
        else:
            algorithms = tuple(dict.fromkeys(algorithms))
        if not algorithms:
            raise ValueError("Select at least one saved algorithm for Figure 11.")
        for algorithm in algorithms:
            _evaluation_label(algorithm)
            source_root = root if algorithm == "stratoq" or baseline_root is None else baseline_root
            sources[algorithm] = saved_run(source_root, result_names.get(algorithm, algorithm))

    def simulate(directory):
        settings = None
        grid = None
        frames = []
        recovery_frames = []
        actual_inputs = None
        for algorithm, snapshot in sources.items():
            frame = pd.read_csv(snapshot / algorithm / "evaluation" / "runs.csv")
            current_grid = set(frame[["topology", "weather", "mean_kbps"]].itertuples(index=False, name=None))
            current_settings = _evaluation_settings(snapshot)
            receipt = json.loads((snapshot / algorithm / "evaluation" / "inputs.json").read_text(encoding="utf-8"))["inputs"]
            expected_grid = {(*key, float(mean)) for key, _ in receipt["scenarios"] for mean in receipt["means"]}
            if current_grid != expected_grid:
                raise ValueError(f"{algorithm} has a partial evaluation grid. Finish the remaining cases before comparison.")
            if not current_grid or (grid is not None and (grid != current_grid or settings != current_settings)):
                raise ValueError(f"Saved {algorithm} results do not match the other evaluation inputs. "
                                 "Use runs with the same topologies, weather, demand levels, horizon and settings.")
            if "input_sha256" not in frame:
                raise ValueError("Legacy results lack input fingerprints. Rerun with the revised project.")
            columns = ["topology", "weather", "mean_kbps", "requested_keys", "input_sha256", "slots", "slot_seconds", "demand_count"]
            if frame[columns].isna().any().any():
                raise ValueError(f"{algorithm} has missing evaluation input data.")
            actual = frame[columns].drop_duplicates().sort_values(columns[:3]).reset_index(drop=True)
            if actual.duplicated(columns[:3]).any() or (actual_inputs is not None and not actual.equals(actual_inputs)):
                raise ValueError(f"{algorithm} uses different actual demands, capacities or active masks.")
            actual_inputs = actual
            grid, settings = current_grid, current_settings
            if "solver" not in frame:
                frame["solver"] = "gurobi"
            frames.append(frame)
            report = snapshot / algorithm / "evaluation" / "reference_report.csv"
            if report.is_file():
                recovery_frames.append(pd.read_csv(report))
        announce(f"{label} Plotting Figure 11 from saved results | "
                 f"{', '.join(_evaluation_label(algorithm) for algorithm in sources)}")
        rows = pd.concat(frames, ignore_index=True)
        rows.to_csv(directory / "runs.csv", index=False)
        plot_stratoq_evaluation(rows, output_dir=directory / "figures", show=show, include_mip_incumbents=True,
                                recovery_rows=pd.concat(recovery_frames, ignore_index=True) if recovery_frames else None)

    parameters = {"sources": {algorithm: snapshot.name for algorithm, snapshot in sources.items()}}
    return _run_stratoq_stage(root, name, mode, label, parameters, simulate)


def run_stratoq_studies(*, modes=None, root=RESULTS, topologies=TOPOLOGIES,
                        weather=WEATHER_SCENARIOS, training_dates=TRAINING_DATES,
                        mean_demands=None, slots=_SLOTS, workers=_WORKERS, seed=_SEED,
                        show=_SHOW, training_options=None, offline_options=None,
                        run_ablation=CONFIG["training"]["run_ablation"], solver=CONFIG["offline"]["solver"],
                        case_range=None, overwrite=False, failure_mode=None, retry_slot_minutes=None):
    """Run the stages in order for existing scripts that use the combined entry point."""
    modes = modes or {}
    topologies, weather = tuple(topologies), tuple(weather)
    means = None if mean_demands is None else tuple(mean_demands)
    common = dict(root=root, slots=slots, show=show)
    training_mode = _mode("training", modes.get("training"))
    if training_mode in ("redo", "resume"):
        run_training_trajectories(mode=modes.get("training_trajectories"),
                                  dates=training_dates, **common)
    output = run_stratoq_training(mode=training_mode, topologies=topologies, workers=workers, seed=seed,
                                  training_options=training_options, run_ablation=run_ablation, solver=solver, **common)
    for algorithm in ("optimal", "scarq", "mcrq", "stratoq"):
        selection = _mode(algorithm, modes.get(algorithm))
        if (_EXECUTION["continue_from"] and algorithm != "stratoq" and algorithm not in modes
                and selection == "resume" and case_range is None and not overwrite):
            selection = "read"
        output.update(run_stratoq_evaluation(
            algorithm, mode=selection, topologies=topologies, weather=weather,
            mean_demands=means, workers=workers, seed=seed, offline_options=offline_options,
            solver=solver, case_range=case_range, overwrite=overwrite, failure_mode=failure_mode,
            retry_slot_minutes=retry_slot_minutes, **common,
        ))
    selected = [algorithm for algorithm in _ALGORITHMS if output.get(algorithm) is not None]
    if (case_range is None and selected) or _mode("comparison", modes.get("comparison")) == "read":
        output.update(run_stratoq_comparison(algorithms=selected, mode=modes.get("comparison"), root=root, show=show))
    return output


def show_saved_runs(outputs):
    """Display links to saved figures and data from a Jupyter notebook."""
    from IPython.display import FileLink, Markdown, display

    cwd = Path.cwd()
    for name, directory in outputs.items():
        if directory is None:
            continue
        display(Markdown(f"**{name.replace('_', ' ')}**  \n`{directory}`"))
        for file in sorted(directory.rglob("*")):
            if "slots" in file.relative_to(directory).parts:
                continue
            if file.suffix in (".csv", ".pdf", ".jsonl", ".log") or file.name == "trajectories.npz":
                path = file.resolve()
                display(FileLink(path.relative_to(cwd) if path.is_relative_to(cwd) else path))
