"""Shared case recovery and reporting for the Figure 11 evaluations."""
from time import monotonic
from collections import Counter
import csv

from runs import announce, atomic_output, read_rows, write_rows, case_selection, overwrite_checkpoint

# Only the recovery policy is independent of base-grid solver inputs.
RECOVERY_KEYS = ("failure_mode", "retry_slot_minutes")
REPORT_COLUMNS = (
    "topology", "weather", "algorithm", "mean_kbps", "result", "base_slot_seconds",
    "base_status", "attempts", "solution_slot_seconds", "solver_status", "served_keys",
    "requested_keys", "solution_requested_keys", "stored_keys", "objective_bound",
    "mip_gap", "left_neighbor_kbps", "right_neighbor_kbps", "solver_message",
    "case_index", "base_solver", "solution_solver", "base_samples", "accepted_samples", "expected_samples",
)


def successful(row):
    statuses = {"optimal": ("optimal", "gap_limit", "time_limit"), "stratoq": ("ok",)}.get(
        row["algorithm"], ("optimal",))
    return row["status"] in statuses and all(
        row[k] is not None for k in ("served_keys", "stored_keys", "peak_stored_keys")
    )


def reference_sweep(scenarios, means, algorithm, file, *, seed, time_limit, mip_gap,
                    scenario_hashes, progress, resume, retry_scenario,
                    failure_mode, retry_slot_minutes, solver="gurobi", case_range=None, overwrite=False,
                    samples=1, case_runner=None, workers=1):
    from jobs import EVAL_COLUMNS, evaluation_input, scenario_digest, offline_case, case_line, ordered_jobs

    case_runner = offline_case if case_runner is None else case_runner
    def accepted(rows):
        return rows is not None and len(rows) == samples and all(successful(r) for r in rows)

    def status(rows):
        return ",".join(sorted({r["status"] for r in rows})) if rows else "not_run"

    def average(rows, field):
        values = [r[field] for r in rows] if rows else []
        return sum(values) / len(values) if values and all(v is not None for v in values) else None

    def group_rows(path):
        groups = {}
        for row in read_rows(path, EVAL_COLUMNS):
            groups.setdefault(key_of(row), []).append(row)
        for key, rows in groups.items():
            rows.sort(key=lambda r: r["sample"])
            if [r["sample"] for r in rows] != list(range(1, len(rows)+1)) or len(rows) > samples:
                raise ValueError(f"Duplicate or invalid sample in checkpoint: {key}")
            if len({r["solver"] for r in rows}) != 1:
                raise ValueError(f"Mixed solvers within one attempt: {key}")
        return groups

    def journal():
        write_rows(attempt_file, EVAL_COLUMNS, (r for group in attempts.values() for r in group))

    if failure_mode not in ("stop", "skip", "interpolate", "larger_slots"):
        raise ValueError("offline.failure_mode must be stop, skip, interpolate or larger_slots.")
    if any(type(m) is not int or m <= 0 for m in retry_slot_minutes):
        raise ValueError("offline.retry_slot_minutes must contain positive integer minutes.")
    if failure_mode == "larger_slots" and retry_scenario is None:
        raise ValueError("Larger-slot recovery requires a scenario builder.")

    attempt_file = file.with_name("reference_attempts.csv")
    history_file = file.with_name("reference_superseded.csv")
    report_file = file.with_name("reference_report.csv")
    log_file = file.with_name("reference_report.log")
    if not resume:
        for path in (file, attempt_file, history_file, report_file, log_file, file.with_name("failed_case.csv")):
            path.unlink(missing_ok=True)

    # The atomic attempt journal is authoritative. Import existing base successes
    # from runs.csv (including checkpoints made before recovery was introduced).
    key_of = lambda row: (row["topology"], row["weather"], row["mean_kbps"], row["slot_seconds"])
    attempts = group_rows(attempt_file)
    for key, rows in group_rows(file).items():
        if accepted(rows):
            attempts.setdefault(key, rows)
    if not attempt_file.exists():
        for key, rows in group_rows(file.with_name("failed_case.csv")).items():
            if not accepted(rows):
                attempts.setdefault(key, rows)

    prior_report = {}
    if report_file.exists():
        with report_file.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = int(row["topology"]), row["weather"], float(row["mean_kbps"])
                prior_report[key] = row

    expected = [(key, mean) for key in scenarios for mean in means]
    indexes, selected = case_selection([(*key, mean) for key, mean in expected], case_range)
    expected_set = set(indexes)
    base_seconds = {key: scenario[3].THETA for key, scenario in scenarios.items()}
    for attempt_key, rows in attempts.items():
        if attempt_key[:3] not in expected_set:
            raise ValueError("Unexpected evaluation attempt in checkpoint.")
        key = attempt_key[:2]
        syst = scenarios[key][3]
        if attempt_key[3] < syst.THETA or any(
                r["algorithm"] != algorithm or r["slot_seconds"] * r["slots"] != syst.THETA * len(syst.T)
                for r in rows):
            raise ValueError("Evaluation checkpoint has a different algorithm or time horizon.")
        for row in rows:
            row["case_index"] = indexes[attempt_key[:3]]
        if attempt_key[3] == syst.THETA:
            _, digest, requested = evaluation_input(scenarios[key], attempt_key[2], seed, scenario_hashes[key])
            if any(r["input_sha256"] != digest or r["requested_keys"] != requested for r in rows):
                raise ValueError("Saved evaluation inputs differ; use redo or a new output directory.")

    replaced, mark, overwrite_file = overwrite_checkpoint(file, indexes, selected, solver, overwrite, resume=resume)
    journal()

    def needs_base(case_key):
        if case_key not in selected or indexes[case_key] in replaced:
            return False
        old = attempts.get((*case_key, base_seconds[case_key[:2]]))
        return old is None or overwrite or (not accepted(old) and
            (old[0]["solver"] != solver or case_range is not None or failure_mode == "stop"))

    jobs = ((key, scenarios[key], mean, algorithm, samples, seed, time_limit, mip_gap, scenario_hashes[key], solver)
            for key, mean in expected if needs_base((*key, mean)))
    base_results = ordered_jobs(case_runner, jobs, workers)
    base_rows, report = [], []
    started = monotonic()
    retry_cache = {}
    for index, (key, mean) in enumerate(expected, 1):
        scenario = scenarios[key]
        syst = scenario[3]
        theta = base_seconds[key]
        horizon = theta * len(syst.T)
        case_key = (*key, mean)
        base_key = (*case_key, theta)
        in_range = case_key in selected
        old = attempts.get(base_key)
        force = in_range and overwrite and index not in replaced
        # Only selected base cases can invoke a solver. The parent writes
        # each complete sample group, including failed/partial attempts.
        if needs_base(case_key):
            base = next(base_results)
            for row in base:
                row.update(solver=solver, case_index=index)
            if old is not None:
                previous = [r for k, group in attempts.items() if k[:3] == case_key for r in group] if force else old
                write_rows(history_file, EVAL_COLUMNS, previous, append=True)
            if force:
                attempts = {k: group for k, group in attempts.items() if k[:3] != case_key}
            attempts[base_key] = base
            journal()
            reused = False
        else:
            base, reused = old, True
        if base is None:
            # A partial sweep has not attempted this case; do not interpolate it.
            report.append(dict(topology=key[0], weather=key[1], algorithm=algorithm, mean_kbps=mean,
                               result="not_run", base_slot_seconds=theta, case_index=index, expected_samples=samples))
            continue
        chosen = base if accepted(base) else None
        tried = [base]
        if progress and in_range and not reused:
            case_line(base, index, len(expected), started, expected_samples=samples)

        # 2. Reuse existing coarser attempts outside the selected range; only
        # selected cases can create new retries.
        existing = sorted((k[3], r) for k, r in attempts.items() if k[:3] == case_key and k[3] > theta)
        prior = prior_report.get(case_key)
        if chosen is None and (failure_mode == "larger_slots" or not in_range):
            if in_range:
                candidates = sorted(set(m * 60 for m in retry_slot_minutes))
            elif prior is None:
                candidates = [sec for sec, _ in existing]
            elif prior["result"] == "larger_slot":
                candidates = [int(float(prior["solution_slot_seconds"]))]
            else:
                candidates = []
            for seconds in candidates:
                if seconds <= theta or horizon % seconds:
                    continue
                attempt_key = (*case_key, seconds)
                if not in_range:
                    row = attempts[attempt_key]
                    reused_retry = True
                else:
                    cache_key = (*key, seconds, horizon)
                    if cache_key not in retry_cache:
                        coarse = retry_scenario(key, seconds, horizon)
                        if coarse[3].THETA != seconds or len(coarse[3].T) * seconds != horizon:
                            raise ValueError("Retry scenario changed the requested horizon.")
                        retry_cache[cache_key] = coarse, scenario_digest(coarse)
                    coarse, coarse_hash = retry_cache[cache_key]
                    row = attempts.get(attempt_key)
                    if row is not None:
                        _, digest, requested = evaluation_input(coarse, mean, seed, coarse_hash)
                        if any(r["input_sha256"] != digest or r["requested_keys"] != requested for r in row):
                            raise ValueError("Saved coarse-grid inputs differ; use redo or a new output directory.")
                    if row is None or (not accepted(row) and (row[0]["solver"] != solver or case_range is not None)):
                        previous = row
                        row = case_runner((key, coarse, mean, algorithm, samples, seed, time_limit, mip_gap, coarse_hash, solver))
                        for sample_row in row:
                            sample_row.update(solver=solver, case_index=index)
                        if previous is not None:
                            write_rows(history_file, EVAL_COLUMNS, previous, append=True)
                        attempts[attempt_key] = row
                        journal()
                        reused_retry = False
                    else:
                        reused_retry = True
                tried.append(row)
                if progress and in_range and not reused_retry:
                    case_line(row, index, len(expected), started, expected_samples=samples)
                if accepted(row):
                    chosen = row
                    break

        # 3. The base-grid CSV never contains estimates or coarser solutions.
        # Missing objectives are explicit, while their original input hashes remain.
        if accepted(base):
            base_rows.extend(base)
        else:
            # Do not use a partial MCR-Q average; keep only input placeholders
            # on the base grid. Actual sample attempts remain in the journal.
            base_rows.extend(dict(base[0], sample=i, status="skipped", served_keys=None, stored_keys=None,
                                  peak_stored_keys=None, objective_bound=None, mip_gap=None,
                                  solver_message=base[-1]["solver_message"])
                             for i in range(1, samples+1))
        result = ("solved" if chosen is base else "larger_slot" if chosen else "skipped")
        report.append(dict(
            topology=key[0], weather=key[1], algorithm=algorithm, mean_kbps=mean,
            result=result, base_slot_seconds=theta, base_status=status(base),
            attempts="; ".join(f"{group[0]['slot_seconds']}s:{group[0]['solver']}:{status(group)}" for group in tried),
            solution_slot_seconds=chosen[0]["slot_seconds"] if chosen else None,
            solver_status=status(chosen) if chosen else None,
            served_keys=average(chosen, "served_keys"), requested_keys=base[0]["requested_keys"],
            solution_requested_keys=chosen[0]["requested_keys"] if chosen else None,
            stored_keys=average(chosen, "stored_keys"),
            objective_bound=average(chosen, "objective_bound"), mip_gap=average(chosen, "mip_gap"),
            solver_message=(chosen or tried[-1])[-1]["solver_message"],
            case_index=index, base_solver=base[0]["solver"], solution_solver=chosen[0]["solver"] if chosen else None,
            base_samples=len(base), accepted_samples=len(chosen) if chosen else 0, expected_samples=samples,
        ))
        if in_range and chosen is None and failure_mode == "stop":
            write_rows(file.with_name("failed_case.csv"), EVAL_COLUMNS, base)
            raise RuntimeError(f"{algorithm} failed on T{key[0]} / {key[1]} / {mean:g} kb/s: {base[-1]['solver_message']}."
                               " Change failure_mode or resume to retry.")
        if in_range:
            mark(index)

    base_results.close()

    # 4. Interpolate served-bit objectives after all base solves. Use only
    # successful, same-topology/weather/slot neighbors; never extrapolate.
    solved = {}
    for row in report:
        if row["result"] == "solved" and row["solver_status"] in ("optimal", "gap_limit", "ok"):
            solved.setdefault((row["topology"], row["weather"], row["base_slot_seconds"]), []).append(row)
    for row in report:
        key = row["topology"], row["weather"], row["mean_kbps"]
        # A range update must not remove an earlier interpolation outside its range.
        preserve = key not in selected and prior_report.get(key, {}).get("result") == "interpolated"
        if row["result"] != "skipped" or (failure_mode != "interpolate" and not preserve):
            continue
        neighbors = sorted(solved.get((row["topology"], row["weather"], row["base_slot_seconds"]), []),
                           key=lambda r: r["mean_kbps"])
        x = row["mean_kbps"]
        left = next((r for r in reversed(neighbors) if r["mean_kbps"] < x), None)
        right = next((r for r in neighbors if r["mean_kbps"] > x), None)
        if left is None or right is None:
            continue
        fraction = (x - left["mean_kbps"]) / (right["mean_kbps"] - left["mean_kbps"])
        value = left["served_keys"] + fraction * (right["served_keys"] - left["served_keys"])
        row.update(result="interpolated", served_keys=min(row["requested_keys"], max(0., value)),
                   left_neighbor_kbps=left["mean_kbps"], right_neighbor_kbps=right["mean_kbps"])

    write_rows(file, EVAL_COLUMNS, base_rows)
    write_rows(report_file, REPORT_COLUMNS, report)
    file.with_name("failed_case.csv").unlink(missing_ok=True)
    overwrite_file.unlink(missing_ok=True)
    counts = Counter(r["result"] for r in report)
    solver_counts = Counter(r["solver_status"] for r in report if r["result"] == "solved")
    backends = Counter(r["solution_solver"] for r in report if r["result"] in ("solved", "larger_slot"))
    header = f"{algorithm.upper()} evaluation recovery | mode={failure_mode} | solver={solver} | range={case_range or 'all'} | retry_minutes={list(retry_slot_minutes)}"
    summary = ["Result               Cases",
               *[f"{name:<20} {counts[name]:>5}" for name in ("solved", "larger_slot", "interpolated", "skipped", "not_run")],
               f"{'Total':<20} {len(report):>5}",
               f"Base successes: {counts['solved']}; base failures: {len(report) - counts['solved'] - counts['not_run']}",
               "Base accepted solver statuses: " + (", ".join(f"{status}={n}" for status, n in sorted(solver_counts.items())) or "none"),
               "Accepted solutions by backend: " + (", ".join(f"{name}={n}" for name, n in sorted(backends.items())) or "none")]
    # Full table in the log; concise exception table in the notebook.
    with atomic_output(log_file, "w") as stream:
        stream.write(header + "\n" + "\n".join(summary) + "\n\n")
        writer = csv.DictWriter(stream, REPORT_COLUMNS, extrasaction="ignore", delimiter="\t")
        writer.writeheader()
        writer.writerows(report)
    if progress:
        announce(f"{algorithm.upper()} | " + " | ".join(f"{key} {count}" for key, count in counts.items()))
        exceptional = [r for r in report if r["result"] not in ("solved", "not_run")]
        if exceptional:
            announce(f"{'Case':>5} {'T':<3} {'Weather':<16} {'kb/s':>6} {'Base status':<24} {'Result':<15} {'Slot (s)':>8}")
            for row in exceptional[:5]:
                announce(f"{row['case_index']:>5} {row['topology']:<3} {row['weather']:<16} {row['mean_kbps']:>6g} "
                         f"{row['base_status']:<24} {row['result']:<15} {str(row['solution_slot_seconds'] or '-'):>8}")
            if len(exceptional) > 5:
                announce(f"{len(exceptional) - 5} more in {report_file.name}")
    return base_rows
