"""Persist progress and publish complete experiment runs."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from shutil import rmtree
from uuid import uuid4

from filelock import FileLock
from tqdm.auto import tqdm as _tqdm

from config import CONFIG, CONFIG_FILE

# Invalidate all pre-refactor runs: they used a different formulation and demand inputs.
RUN_SCHEMA = 3

_PROGRESS = ContextVar("progress_file", default=None)


def record_progress(stage, completed=None, total=None):
    file = _PROGRESS.get()
    if file is not None:
        event = dict(time=datetime.now(timezone.utc).isoformat(), stage=stage,
                     completed=completed, total=total)
        with file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")


class tqdm(_tqdm):
    def display(self, *args, **kwargs):
        record_progress(self.desc, self.n, self.total)
        return super().display(*args, **kwargs)


def announce(message):
    record_progress(message)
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


def _fingerprint(overrides):
    defaults = {key: value for key, value in CONFIG.items() if key not in ("execution", "simulations")}
    defaults["offline"] = {k: v for k, v in defaults["offline"].items() if k != "solver_log"}
    # Exclude only display and case-level scheduling controls; seed and solver
    # parameters remain part of the numerical identity.
    options = {k: v for k, v in overrides.items() if k not in ("workers", "show", "progress")}
    root = CONFIG_FILE.parent
    sources = sorted(root.glob("*.py")) + sorted((root / "problems").glob("*.py"))
    sources += sorted((root / "balloon_qnet").rglob("*.py"))
    data = root / CONFIG["mobility"]["dataset_dir"]
    sources += sorted(p for p in data.rglob("*") if p.is_file())
    override = root / CONFIG["mobility"]["era5_override_dir"]
    if override.exists():
        sources += sorted(override.glob("*.nc"))
    digest = hashlib.sha256(json.dumps((RUN_SCHEMA, defaults, options), sort_keys=True,
                                      default=_json_default).encode())
    for source in sources:
        digest.update(str(source.relative_to(root) if source.is_relative_to(root) else source).encode())
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _matches(directory, fingerprint):
    return _read_json(directory / "run.json").get("fingerprint") == fingerprint


def check_inputs(path, inputs, *, resume=True):
    """Protect direct notebook/helper calls that do not use simulation_run."""
    path = Path(path)
    payload = {"schema": RUN_SCHEMA, "inputs": inputs}
    # Canonicalize tuples and path-like objects exactly as they appear on disk.
    payload = json.loads(json.dumps(payload, sort_keys=True, default=_json_default))
    if resume and path.is_file():
        if _read_json(path) != payload:
            raise ValueError(f"Saved inputs changed in {path.parent}. Select redo or a new directory.")
        return
    if resume and not path.exists() and (path.with_name("runs.csv").exists()
                                         or path.with_name("checkpoint.pt").exists()):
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
        if tuple(reader.fieldnames) != tuple(columns):
            raise ValueError(f"Unrecognized checkpoint columns in {path}. File left intact.")
        try:
            for row in reader:
                if None in row or None in row.values():
                    continue
                try:
                    for key, value in row.items():
                        if not value and key in ("mip_gap", "objective_bound", "solver_message",
                                                  "served_keys", "stored_keys", "peak_stored_keys"):
                            row[key] = None
                        elif key in ("algorithm", "weather", "status", "solver_message", "input_sha256", "trajectory"):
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


def evaluation_cases(path, columns, algorithm, expected, *, resume):
    """Read complete cases from the single atomic evaluation CSV."""
    groups = {}
    if resume:
        for row in read_rows(path, columns):
            key = row["topology"], row["weather"], row["mean_kbps"]
            if row["algorithm"] != algorithm or key not in expected:
                raise ValueError(f"Unexpected saved case in {path}: {key}")
            groups.setdefault(key, []).append(row)
    complete = {}
    for key, rows in groups.items():
        if sorted(r["sample"] for r in rows) != list(expected[key]):
            raise ValueError(f"Incomplete or duplicate samples in atomic checkpoint: {key}")
        if all(r["served_keys"] is not None and r["stored_keys"] is not None
               and r["peak_stored_keys"] is not None for r in rows):
            complete[key] = rows
    if not resume or not path.exists():
        write_rows(path, columns, [])
    return complete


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
def simulation_run(root, simulation, mode="resume", *, overrides=None):
    """One locked staging folder, immutable completed runs, one atomic pointer."""
    if mode not in ("redo", "read", "resume"):
        raise ValueError(f"Unknown mode {mode!r}.")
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
        fingerprint = _fingerprint(parameters)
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
        if not continuing:
            if mode == "resume" and (folder / "latest.json").is_file():
                current = saved_run(root, simulation)
                if _matches(current, fingerprint):
                    announce(f"[{simulation}] Reusing complete run | {current}")
                    yield current, False
                    return
            pending.mkdir(exist_ok=True)
            with atomic_output(pending / "config.toml") as stream:
                stream.write(CONFIG_FILE.read_bytes())
            _write_json(pending / "run.json", dict(fingerprint=fingerprint, overrides=parameters))
        token = _PROGRESS.set(pending / "progress.jsonl")
        try:
            announce(f"[{simulation}] {'Resuming saved progress' if continuing else 'Starting'}")
            yield pending, True
            record_progress("Complete")
        except BaseException:
            record_progress("Interrupted")
            raise
        finally:
            _PROGRESS.reset(token)
        _publish(folder, pending)
