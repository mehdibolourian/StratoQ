"""Persist progress and publish complete experiment runs."""

from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from shutil import rmtree, copytree
from uuid import uuid4

from filelock import FileLock
from tqdm.auto import tqdm

from config import CONFIG, CONFIG_FILE

RUN_SCHEMA = 3


def announce(message):
    print(message, flush=True)


def _json_default(value):
    if isinstance(value, PathLike):
        return str(value)
    if isinstance(value, range):
        return list(value)
    raise TypeError(f"Run settings cannot represent {type(value).__name__}.")


def _write_json(path, data):
    with atomic_output(path, "w") as stream:
        stream.write(json.dumps(data, indent=2, default=_json_default) + "\n")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fingerprint(overrides, *, planning=False):
    config = CONFIG
    defaults = {key: value for key, value in config.items() if key not in ("execution", "simulations")}
    if "training" in defaults:
        defaults["training"] = {k: v for k, v in defaults["training"].items()
                                if k not in ("episodes", "log_interval", "run_ablation")}
    defaults["offline"] = {k: v for k, v in defaults["offline"].items() if k not in ("solver_log", "failure_mode", "retry_slot_minutes", "solver")}
    # Training checks the episode limit separately from the numerical inputs.
    options = {k: v for k, v in overrides.items() if k not in ("workers", "show", "progress")}
    root = CONFIG_FILE.parent
    digest = hashlib.sha256(json.dumps((RUN_SCHEMA, defaults, options), sort_keys=True,
                                      default=_json_default).encode())
    sources = sorted(root.glob("*.py")) + sorted((root / "problems").glob("*.py"))
    sources += sorted((root / "balloon_qnet").rglob("*.py"))
    # Only exact, numerically equivalent file versions can resume the same experiment.
    versions = root / "problems" / "resume_compatibility.json"
    compatible = _read_json(versions) if versions.is_file() else {}
    if not planning:
        compatible.update(compatible.get("outside_planning", {}))
    for source in sources:
        digest.update(str(source.relative_to(root)).encode())
        checksum = hashlib.sha256(source.read_bytes()).hexdigest()
        digest.update(bytes.fromhex(compatible.get(checksum, checksum)))
    data = root / config["mobility"]["dataset_dir"]
    sources = sorted(p for p in data.rglob("*") if p.is_file())
    override = root / config["execution"]["results_dir"] / "cache" / "era5"
    if override.exists():
        sources += sorted(override.glob("*.nc"))
    for source in sources:
        digest.update(str(source.relative_to(root) if source.is_relative_to(root) else source).encode())
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _matches(directory, fingerprint):
    return _read_json(directory / "run.json").get("fingerprint") == fingerprint


def check_inputs(path, inputs, *, resume=True, allow_extension=False):
    """Protect direct notebook/helper calls that do not use simulation_run."""
    path = Path(path)
    payload = {"schema": RUN_SCHEMA, "inputs": inputs}
    # Canonicalize tuples and path-like objects exactly as they appear on disk.
    payload = json.loads(json.dumps(payload, sort_keys=True, default=_json_default))
    if resume and path.is_file():
        saved = _read_json(path)
        if saved == payload:
            return
        if allow_extension and inputs["episodes"] > saved["inputs"]["episodes"]:
            saved["inputs"]["episodes"] = inputs["episodes"]
        if saved != payload:
            raise ValueError(f"Saved inputs changed in {path.parent}. Select redo or a new directory.")
    if resume and not path.exists() and (path.with_name("runs.csv").exists()
                                         or path.with_name("checkpoint.pt").exists()
                                         or path.with_name("reference_attempts.csv").exists()):
        raise ValueError(f"Missing input receipt for existing results in {path.parent}. Start a new run.")
    with atomic_output(path, "w") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)


@contextmanager
def atomic_output(path, mode="wb"):
    """Replace a file only after its new contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if "b" in mode else dict(newline="", encoding="utf-8")
    with NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_rows(path, columns, rows, *, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if append and path.exists():
        # Strip a torn last record before writing the next complete record.
        with path.open("r+b") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            if end:
                f.seek(end - 1)
                if f.read(1) != b"\n":
                    f.seek(0)
                    prefix = f.read()
                    f.truncate(prefix.rfind(b"\n") + 1)
    stream = (path.open("a", newline="", encoding="utf-8") if append else atomic_output(path, "w"))
    with stream as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        if file.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)
        if append:
            file.flush()
            os.fsync(file.fileno())


def read_rows(path, columns):
    """Recover complete CSV records, ignoring a torn final write."""
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open(newline="", encoding="utf-8", errors="replace") as file:
        lines = (line for line in file if line.endswith("\n"))
        reader = csv.DictReader(lines, strict=True)
        if reader.fieldnames is None:
            return
        legacy_evaluation = (tuple(columns[-2:]) == ("solver", "case_index")
                             and tuple(reader.fieldnames) == tuple(columns[:-2]))
        if tuple(reader.fieldnames) != tuple(columns) and not legacy_evaluation:
            raise ValueError(f"Unrecognized checkpoint columns in {path}. File left intact.")
        try:
            for row in reader:
                if None in row or None in row.values():
                    continue
                if legacy_evaluation:
                    row.update(solver="gurobi", case_index="")
                try:
                    for key, value in row.items():
                        if not value and key in ("mip_gap", "objective_bound", "solver_message",
                                                  "served_keys", "stored_keys", "peak_stored_keys"):
                            row[key] = None
                        elif key == "case_index":
                            row[key] = int(value) if value else None
                        elif key in ("algorithm", "weather", "status", "solver_message", "input_sha256", "trajectory", "solver"):
                            if not value:
                                raise ValueError
                        elif key in ("topology", "sample", "hap_count", "episode", "slot_seconds", "slots", "demand_count", "active_demands"):
                            row[key] = int(value)
                        else:
                            row[key] = float(value)
                            if not math.isfinite(row[key]):
                                raise ValueError
                except ValueError:
                    continue
                if row.get("status") == "interrupted":
                    continue
                if "served_keys" in row and row.get("status", "ok") in ("optimal", "ok"):
                    if any(row.get(k) is None for k in ("served_keys", "stored_keys", "peak_stored_keys") if k in row):
                        continue
                yield row
        except csv.Error:
            if next(lines, None) is not None:
                raise


def saved_run(root, simulation):
    """Locate the current complete results for a simulation."""
    folder = Path(root) / simulation
    manifest = folder / "latest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"No complete {simulation} run in {folder}. Select mode='resume' first.")
    current = folder / _read_json(manifest)["current"]
    if not current.is_dir():
        raise FileNotFoundError(f"Saved run directory is missing: {current}")
    return current


def _publish(folder, pending):
    generation = uuid4().hex
    current = Path("completed") / generation
    (folder / "completed").mkdir(exist_ok=True)
    # Record target before moving staging; a restart can finish either step.
    with atomic_output(folder / ".publishing.json", "w") as stream:
        json.dump({"current": current.as_posix()}, stream)
    _finish_publication(folder)


def _finish_publication(folder):
    marker = folder / ".publishing.json"
    pair = _read_json(marker)
    target = folder / pair["current"]
    pending = folder / "in-progress"
    if pending.exists():
        if target.exists():
            raise RuntimeError("Both staged and published results exist; no data was deleted.")
        pending.replace(target)
    if not target.is_dir():
        raise RuntimeError("Publication target missing; no result pointer changed.")
    with atomic_output(folder / "latest.json", "w") as stream:
        json.dump(pair, stream)
    marker.unlink()


@contextmanager
def simulation_run(root, simulation, mode="resume", *, overrides=None, recovery_policy=None,
                   merge_evaluation=False, reuse_grid=False, training_episodes=None):
    """One locked staging folder, immutable completed runs, one atomic pointer."""
    if mode not in ("redo", "read", "resume"):
        raise ValueError(f"Unknown mode {mode!r}.")
    if training_episodes is not None and (type(training_episodes) is not int or training_episodes < 1):
        raise ValueError("training.episodes must be a positive integer.")
    folder = Path(root) / simulation
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / ".run.lock", timeout=0):
        if (folder / ".publishing.json").exists():
            _finish_publication(folder)
        if mode == "read":
            yield saved_run(root, simulation), False
            return
        pending = folder / "in-progress"
        parameters = dict(overrides or {})
        fingerprint = _fingerprint(parameters, planning=simulation == "planning")
        if pending.exists() and mode == "redo":
            rmtree(pending)
        continuing = pending.exists()
        if continuing and not (pending / "run.json").is_file():
            # A crash before metadata publication cannot have computed results.
            if any(f.name not in ("config.toml", "run.tmp") for f in pending.iterdir()):
                raise ValueError(f"Missing run metadata in {pending}; work left intact.")
            continuing = False
        if continuing and not _matches(pending, fingerprint):
            raise ValueError(f"{simulation} inputs/code changed. Restore settings, use another results folder or redo.")
        if continuing and training_episodes is not None:
            if training_episodes < _read_json(pending / "run.json")["training_episodes"]:
                raise ValueError("Cannot reduce the episode limit of a pending run.")
        if not continuing:
            if mode == "resume" and (folder / "latest.json").is_file():
                current = saved_run(root, simulation)
                if _matches(current, fingerprint):
                    extend_training = False
                    if training_episodes is not None:
                        previous = _read_json(current / "run.json")["training_episodes"]
                        if training_episodes < previous:
                            raise ValueError("Cannot reduce the episode limit. Use read or a separate training stage.")
                        extend_training = training_episodes > previous
                    if merge_evaluation or extend_training:
                        if reuse_grid:
                            report = next(current.glob("*/evaluation/reference_report.csv"), None)
                            if report and report.with_name("runs.csv").is_file():
                                with report.open(newline="", encoding="utf-8") as stream:
                                    rows = list(csv.DictReader(stream))
                                count = len(parameters["topologies"]) * len(parameters["weather"]) * len(parameters["mean_demands"])
                                if len(rows) == count and all(r["result"] == "solved" for r in rows):
                                    announce(f"[{simulation}] Reused {count} cases")
                                    yield current, False
                                    return
                        # Copy, do not edit the published snapshot. Only publish after the update succeeds.
                        staging = folder / ".copying"
                        if staging.exists():
                            rmtree(staging)
                        copytree(current, staging)
                        staging.replace(pending)
                        continuing = True
                    else:
                        if recovery_policy is not None and _read_json(current / "run.json").get("recovery_policy") != recovery_policy:
                            raise ValueError("Reference recovery policy changed since completion. Use redo or a new results directory.")
                        announce(f"[{simulation}] Reused")
                        yield current, False
                        return
                elif training_episodes is not None:
                    raise ValueError(f"{simulation} inputs/code changed. Restore the settings or use a new stage.")
                elif merge_evaluation:
                    raise ValueError(f"{simulation} saved inputs/code differ; use another result name/root or redo the full grid.")
            pending.mkdir(exist_ok=True)
        if not continuing or training_episodes is not None:
            with atomic_output(pending / "config.toml") as stream:
                stream.write(CONFIG_FILE.read_bytes())
            metadata = dict(fingerprint=fingerprint, overrides=parameters)
            if training_episodes is not None:
                metadata["training_episodes"] = training_episodes
            _write_json(pending / "run.json", metadata)
        if recovery_policy is not None:
            metadata = _read_json(pending / "run.json")
            if metadata.get("recovery_policy") != recovery_policy:
                metadata["recovery_policy"] = recovery_policy
                _write_json(pending / "run.json", metadata)
                with atomic_output(pending / "config.toml") as stream:
                    stream.write(CONFIG_FILE.read_bytes())
        announce(f"[{simulation}] {'Resuming' if continuing else 'Starting'}")
        yield pending, True
        _publish(folder, pending)


def case_selection(expected, case_range=None):
    """Stable, 1-based inclusive indexes in the original ordered full grid."""
    indexes = {key: index for index, key in enumerate(expected, 1)}
    if case_range is None:
        return indexes, set(indexes)
    if (len(case_range) != 2 or any(type(i) is not int for i in case_range)
            or not 1 <= case_range[0] <= case_range[1] <= len(indexes)):
        raise ValueError(f"case_range must be two inclusive integers in [1, {len(indexes)}].")
    lo, hi = case_range
    return indexes, {key for key, number in indexes.items() if lo <= number <= hi}


def overwrite_checkpoint(file, indexes, selected, solver, overwrite, *, resume=True):
    """One pending overwrite request; completed cases survive interruption."""
    path = file.with_name("overwrite_pending.json")
    if not resume:
        path.unlink(missing_ok=True)
    plan = {"cases": sorted(indexes[key] for key in selected), "solver": solver}
    if path.exists():
        saved = _read_json(path)
        if not overwrite or saved["plan"] != plan:
            raise ValueError("An overwrite is in progress. Resume with the same solver, case_range and overwrite=True.")
        done = set(saved["done"])
    elif overwrite:
        done = set()
        _write_json(path, {"plan": plan, "done": []})
    else:
        done = set()

    def mark(number):
        if overwrite:
            done.add(number)
            _write_json(path, {"plan": plan, "done": sorted(done)})

    return done, mark, path
