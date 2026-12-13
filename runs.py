"""Persist progress and publish complete experiment runs."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from os import PathLike
from pathlib import Path
from shutil import copytree, rmtree
from uuid import uuid4

from filelock import FileLock
from tqdm.auto import tqdm as _tqdm

from config import CONFIG, CONFIG_FILE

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
    tqdm.write(message)


def _json_default(value):
    if isinstance(value, PathLike):
        return str(value)
    if isinstance(value, range):
        return list(value)
    raise TypeError(f"Run settings cannot represent {type(value).__name__}.")


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=_json_default) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fingerprint(overrides):
    defaults = {key: value for key, value in CONFIG.items() if key not in ("execution", "simulations")}
    text = json.dumps((defaults, overrides), sort_keys=True, default=_json_default)
    return hashlib.sha256(text.encode()).hexdigest()


def saved_run(root, simulation):
    """Locate the current complete results for a simulation."""
    folder = Path(root) / simulation
    manifest = folder / "latest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"No complete {simulation} run in {folder}. Select mode='redo' first.")
    current = folder / _read_json(manifest)["current"]
    if not current.is_dir():
        raise FileNotFoundError(f"Saved run directory is missing: {current}")
    return current


def _publish(folder, pending):
    manifest = folder / "latest.json"
    previous = _read_json(manifest) if manifest.exists() else {}
    generation = uuid4().hex
    (folder / "completed").mkdir(exist_ok=True)
    current = Path("completed") / generation
    backup = None
    if previous:
        backup = Path("backup") / Path(previous["current"]).name
        (folder / "backup").mkdir(exist_ok=True)
        target = folder / backup
        temporary = folder / f".backup-{target.name}"
        if temporary.exists():
            rmtree(temporary)
        if not target.exists():
            copytree(folder / previous["current"], temporary)
            temporary.replace(target)

    pending.replace(folder / current)
    try:
        # One atomic update selects both complete runs.
        _write_json(manifest, dict(current=current.as_posix(),
                                   backup=backup.as_posix() if backup else None))
    except OSError:
        (folder / current).replace(pending)
        raise
    for parent, keep in (("completed", current), ("backup", backup)):
        for entry in (folder / parent).glob("*"):
            if entry.is_dir() and (keep is None or entry != folder / keep):
                rmtree(entry)


@contextmanager
def simulation_run(root, simulation, mode, *, overrides=None):
    """Yield the saved directory or a writable staging directory."""
    if mode == "read":
        yield saved_run(root, simulation), False
        return
    if mode not in ("redo", "resume"):
        raise ValueError(f"Unknown mode {mode!r}. Use 'redo', 'read', 'resume' or 'skip'.")

    folder = Path(root) / simulation
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / ".run.lock", timeout=0):
        pending = folder / "in-progress"
        parameters = dict(overrides or {})
        fingerprint = _fingerprint(parameters)
        if pending.exists() and mode == "redo":
            rmtree(pending)
        if pending.exists():
            if _read_json(pending / "run.json")["fingerprint"] != fingerprint:
                raise ValueError("The interrupted run used different settings. Select mode='redo'.")
        else:
            pending.mkdir()
            (pending / "config.toml").write_bytes(CONFIG_FILE.read_bytes())
            _write_json(pending / "run.json", dict(fingerprint=fingerprint, overrides=parameters))
        token = _PROGRESS.set(pending / "progress.jsonl")
        try:
            record_progress("Started" if mode == "redo" else "Resumed")
            yield pending, True
            record_progress("Complete")
        except BaseException:
            record_progress("Interrupted")
            raise
        finally:
            _PROGRESS.reset(token)
        _publish(folder, pending)
