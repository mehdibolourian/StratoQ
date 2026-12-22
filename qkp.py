"""Figures 7 and 9: demand profiles and fixed-path QKP experiment."""
from pathlib import Path

import numpy as np

from config import CONFIG, DEFAULT_WORKERS, sweep
from demands import generate_demands
from runs import announce, read_rows, tqdm, write_rows
from setup import RESULTS, make_system, network_topology, _links, _channel
from mobility import update_coordinates
from problems.offline import fixed_path_qkp_totals

_EXECUTION = CONFIG["execution"]
_QKP = CONFIG["qkp"]
DEMAND_PROFILES = tuple(map(tuple, _QKP["profiles"]))
QKP_DEMANDS = sweep("qkp_sweep")
QKP_SLOT_MINUTES = tuple(_QKP["slot_minutes"])

# QKP analysis
def _qkp_network(syst):
    gnodes, hnodes = network_topology(syst=syst)
    gnodes = [gnodes[index] for index in _QKP["ground_station_indices"]]
    hnodes = [hnodes[_QKP["hap_index"]]]
    update_coordinates("stratotegic", hnodes, syst)
    links = _links(gnodes, hnodes, syst)
    return gnodes, links


def demand_envelopes(mean_demands_mbps=QKP_DEMANDS, *, seed=_EXECUTION["seed"], checkpoint=None):
    """Minimum, median, and maximum daily demand in Mb/s for Figure 7."""
    syst = make_system()
    gnodes, _ = network_topology(syst=syst)
    hours = np.asarray(syst.T) * syst.THETA / 3600
    envelopes = {}
    fields = ("hour", "amp", "noise", "minimum", "median", "maximum")
    if checkpoint is not None:
        groups = {}
        for row in read_rows(checkpoint, fields):
            groups.setdefault((row["amp"], row["noise"]), []).append(row)
        for key, rows in groups.items():
            if key in DEMAND_PROFILES and np.array_equal(hours, [row["hour"] for row in rows]):
                envelopes[key] = tuple(np.asarray([row[field] for row in rows]) for field in fields[3:])
        if envelopes:
            announce(f"[Demand profiles] {len(envelopes)}/{len(DEMAND_PROFILES)} profiles reused")
    for amp, noise in DEMAND_PROFILES:
        if (amp, noise) in envelopes:
            continue
        profiles = np.asarray([
            generate_demands([gnodes[i] for i in _QKP["ground_station_indices"]], syst, mean_kbps=mean * 1e3, amp=amp,
                             noise_std=noise, seed=seed + index)[0].K_REQ
            for index, mean in enumerate(mean_demands_mbps)
        ]) / 1e6
        envelopes[amp, noise] = (
            profiles.min(axis=0), np.median(profiles, axis=0), profiles.max(axis=0),
        )
        if checkpoint is not None:
            rows = (dict(zip(fields, (hour, a, n, *values))) for (a, n), data in envelopes.items()
                    for hour, *values in zip(hours, *data))
            write_rows(checkpoint, fields, rows)
    return hours, {profile: envelopes[profile] for profile in DEMAND_PROFILES}


def run_qkp_analysis(
    mean_demands=QKP_DEMANDS, *, weather_scenarios=tuple(_QKP["weather"]),
    slot_minutes=QKP_SLOT_MINUTES, noise_runs=_QKP["noise_runs"], results_dir=RESULTS, workers=DEFAULT_WORKERS,
    seed=_EXECUTION["seed"], progress=True, archived_clear_geometry=_QKP["archived_clear_geometry"],
    multiplicative_noise=_QKP["multiplicative_noise"], resume=True, solver=CONFIG["offline"]["solver"],
):
    """Measure QKP gain and peak storage for the Timmins–Iroquois Falls path."""
    mean_demands = tuple(dict.fromkeys(mean_demands))
    if not mean_demands or noise_runs < 1:
        raise ValueError("Provide at least one mean demand and one noise run.")
    rows = []
    comparison_minutes = _QKP["comparison_slot_minutes"]
    cases = [(weather, comparison_minutes, DEMAND_PROFILES) for weather in weather_scenarios]
    cases += [("Clear Sky", minutes, (tuple(_QKP["slot_profile"]),))
              for minutes in slot_minutes if minutes != comparison_minutes]
    destination = Path(results_dir) / "qkp"
    file = destination / "runs.csv"
    columns = ("weather", "amp", "noise", "mean_kbps", "slot_minutes", "sample", "requested_keys",
               "served_keys", "served_no_qkp", "peak_stored_keys", "peak_pool_keys")
    saved = {}
    if resume:
        for row in read_rows(file, columns):
            saved[tuple(row[key] for key in columns[:6])] = row
    write_rows(file, columns, saved.values())
    if progress and saved:
        announce(f"[QKP] {len(saved)} saved trials")
    shortest_slots = {weather: min(minutes for name, minutes, _ in cases if name == weather)
                      for weather, _, _ in cases}
    path_rates = {}
    for weather, minutes, profiles in cases:
        syst = make_system(minutes * 60)
        capacities = None
        for amp, noise in profiles:
            label = f"QKP | {weather}, {minutes} min, ({amp:g}, {noise:g})"
            trials = [(weather, amp, noise, mean, minutes, sample) for mean in mean_demands
                      for sample in range(noise_runs if noise else 1)]
            # Keep the original trial index so resumed noise draws are identical.
            missing = [(index, trial) for index, trial in enumerate(trials) if trial not in saved]
            if not missing:
                rows.extend(saved[trial] for trial in trials)
                continue
            if capacities is None:
                shortest = shortest_slots[weather]
                base_minutes = shortest if minutes % shortest == 0 else minutes
                key = (weather, base_minutes)
                if key not in path_rates:
                    base = make_system(base_minutes * 60)
                    gnodes, links = _qkp_network(base)
                    path = (links[0], links[3])  # Source uplink and destination downlink.
                    _channel(path, base, weather, results_dir, f"qkp/{base_minutes}min", workers, progress,
                             archived_clear_geometry=archived_clear_geometry)
                    path_rates[key] = gnodes, np.column_stack([edge.K_MAX for edge in path])
                gnodes, rates = path_rates[key]
                # Coarser slots use the same channel samples at their start times.
                capacities = rates[::minutes // base_minutes] * syst.THETA
                capacities[capacities.min(axis=1) == 0] = 0
            requests = (
                np.asarray(generate_demands(
                    gnodes, syst, mean_kbps=trial[3], amp=amp, noise_std=noise,
                    seed=seed + index, multiplicative_noise=multiplicative_noise,
                )[0].K_REQ) * syst.THETA
                for index, trial in missing
            )
            totals = fixed_path_qkp_totals(capacities, requests, slot_seconds=syst.THETA, solver=solver)
            with tqdm(total=len(trials), initial=len(trials) - len(missing), desc=label,
                      disable=not progress) as bar:
                for (_, trial), values in zip(missing, totals, strict=True):
                    row = dict(zip(columns, (*trial, *(v / 1e3 for v in values)), strict=True))
                    write_rows(file, columns, [row], append=True)
                    saved[trial] = row
                    bar.update()
            rows.extend(saved[trial] for trial in trials)
    write_rows(file, columns, rows)
    return rows
