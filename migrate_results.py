"""Verify and migrate saved runs from the preceding StratoQ_DualSolver release.

Run only while all notebooks/jobs are stopped. No CSV or model is modified.
"""
import argparse
import json
import tomllib
from pathlib import Path
from filelock import FileLock
from runs import _fingerprint, _write_json

def migrate(root):
    previous = json.loads(Path(__file__).with_name("previous_source_hashes.json").read_text(encoding="utf-8"))
    migrated = current = rejected = 0
    for file in sorted(root.glob("*/**/run.json")):
        # Only standard published and pending run metadata, never nested data.
        relative = file.relative_to(root).parts
        if not ((len(relative) == 3 and relative[1] == "in-progress")
                or (len(relative) == 4 and relative[1] == "completed")):
            continue
        with FileLock(root / relative[0] / ".run.lock", timeout=0):
            metadata = json.loads(file.read_text(encoding="utf-8"))
            config = tomllib.loads(file.with_name("config.toml").read_text(encoding="utf-8"))
            options = dict(metadata["overrides"])
            if metadata["fingerprint"] == _fingerprint(options, config=config):
                current += 1
                continue
            if metadata["fingerprint"] != _fingerprint(options, config=config, source_hashes=previous):
                print(f"UNVERIFIED (left intact): {file}")
                rejected += 1
                continue
            # Recovery controls never affected the original baseline solve.
            if options.get("reference_mode") in ("scarq", "mcrq"):
                for key in ("failure_mode", "retry_slot_minutes"):
                    options.pop(key, None)
            backup = file.with_name("run-before-all-recovery.json")
            if not backup.exists():
                _write_json(backup, metadata)
            metadata.update(fingerprint=_fingerprint(options, config=config), overrides=options)
            _write_json(file, metadata)
            print(f"MIGRATED: {file}")
            migrated += 1
    print(f"Migration: {migrated} migrated, {current} already current, {rejected} unverified.")
    return rejected

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    raise SystemExit(int(bool(migrate(args.results))))
