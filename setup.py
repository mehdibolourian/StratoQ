"""Network and channel inputs for the paper's experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
from runs import announce, tqdm

from channel import QKDWeatherModel, populate_key_rates, set_link_active_by_zenith
from data import gs, hap, link, system
from demands import generate_demands
from mobility import TRAINING_DATES, apply_trajectory, station_keeping_trajectory, update_coordinates
from problems.offline import fixed_path_qkp_totals

from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR, sweep

_NETWORK = CONFIG["network"]
_EXECUTION = CONFIG["execution"]
_QKP = CONFIG["qkp"]
RESULTS = RESULTS_DIR
BBOX = CONFIG["mobility"]["weather_bounds"]
SLOT_SECONDS = _NETWORK["slot_seconds"]
DAY_SECONDS = _NETWORK["horizon_seconds"]
WEATHER_SCENARIOS = tuple(CONFIG["mobility"]["weather_scenarios"])
TOPOLOGIES = tuple(_NETWORK["topologies"])
DEMAND_PROFILES = tuple(map(tuple, _QKP["profiles"]))
QKP_DEMANDS = sweep("qkp_sweep")
QKP_SLOT_MINUTES = tuple(_QKP["slot_minutes"])
_GROUND_STATIONS = _NETWORK["ground_stations"]
_HAPS = _NETWORK["hap_positions"]
_TOPOLOGY_NODES = {int(key): value for key, value in _NETWORK["members"].items()}
_NODE_LIMITS = (_NETWORK["receivers"], _NETWORK["transmitters"], _NETWORK["node_key_pool_bits"])


def make_system(slot_seconds=SLOT_SECONDS, *, slots=None):
    """Use a full 24-hour horizon unless a short verification run is requested."""
    if slot_seconds <= 0 or DAY_SECONDS % slot_seconds:
        raise ValueError("slot_seconds must be a positive divisor of the configured horizon.")
    full_day = DAY_SECONDS // slot_seconds
    if slots is not None and not 1 <= slots <= full_day:
        raise ValueError(f"slots must be between 1 and {full_day}.")
    return system(range(full_day if slots is None else slots), slot_seconds, None)


def network_topology(topology=1, *, syst=None):
    """Return ground stations and HAPs in the order used by the policy."""
    syst = make_system() if syst is None else syst
    gs_indices, hap_indices = _TOPOLOGY_NODES[topology]
    stations = []
    for index in gs_indices:
        lon, lat, name = _GROUND_STATIONS[index]
        stations.append(gs(lon, lat, *_NODE_LIMITS, name))
    n = len(syst.T)
    haps = []
    for index in hap_indices:
        lon, lat = _HAPS[index]
        haps.append(hap([lon] * n, [lat] * n, [_NETWORK["hap_altitude_km"]] * n, *_NODE_LIMITS, f"HAP_{index}"))
    return stations, haps


def init_setup_real_planning(syst=None):
    """Load the flight displacement used to evaluate the placement strategies."""
    syst = make_system() if syst is None else syst
    gnodes, hnodes = network_topology(syst=syst)
    update_coordinates("stratotegic", hnodes, syst)
    return gnodes, hnodes, syst


def _links(gnodes, hnodes, syst, topologies=None):
    n = len(syst.T)
    if topologies is None:
        pairs = [(station, platform) for station in gnodes for platform in hnodes]
    else:
        indices = sorted({
            (g, h) for topology in topologies
            for g in _TOPOLOGY_NODES[topology][0] for h in _TOPOLOGY_NODES[topology][1]
        })
        pairs = [(gnodes[g], hnodes[h]) for g, h in indices]
    return [link(source, target, [100] * n, [(0, 0, 0)] * n, [0.0] * n)
            for station, platform in pairs
            for source, target in ((station, platform), (platform, station))]


def _channel(links, syst, weather, results_dir, purpose, workers, progress, *,
             archived_clear_geometry=False, progress_label=None):
    cache_dir = Path(results_dir) / "cache"
    surface = None
    if weather not in ("Clear Sky", "Clear Sky Windy"):
        surface = QKDWeatherModel(weather, BBOX, cache_dir=cache_dir / "era5")
    name = weather.lower().replace(" ", "_")
    populate_key_rates(
        links, syst, wind_speed=(CONFIG["channel"]["windy"]["u_rms"] if weather == "Clear Sky Windy"
                    else CONFIG["channel"]["optical"]["u_rms"]),
        weather_model=surface,
        result_file=cache_dir / "channel" / purpose / f"{name}.npz",
        max_workers=workers, progress=progress, archived_clear_geometry=archived_clear_geometry,
        progress_label=progress_label,
    )


def _select_topologies(gnodes, hnodes, links, syst, topologies, seed):
    for topology in topologies:
        gs_indices, hap_indices = _TOPOLOGY_NODES[topology]
        stations = [gnodes[i] for i in gs_indices]
        platforms = [hnodes[i] for i in hap_indices]
        nodes = set(stations + platforms)
        selected = [edge for edge in links if edge.n1 in nodes and edge.n2 in nodes]
        active = np.ones((len(selected), len(syst.T)), dtype=bool)
        if topology == _NETWORK["dynamic_topology"]:
            active = set_link_active_by_zenith(selected, active, syst.T, seed=seed)
        yield topology, (stations, platforms, selected, syst, active)


def init_setup_real_online_weather(
    topologies=TOPOLOGIES, weather_scenarios=WEATHER_SCENARIOS, *,
    results_dir=RESULTS, workers=DEFAULT_WORKERS, seed=_EXECUTION["seed"], syst=None, progress=True,
    stage="Held-out channels",
):
    """Build the Figure 11 inputs on the measured, held-out flight trace."""
    syst = make_system() if syst is None else syst
    gnodes, hnodes = network_topology(syst=syst)
    update_coordinates("stratotegic", hnodes, syst)
    topologies = tuple(sorted(set(topologies)))
    purpose = "evaluation"
    if 1 not in topologies:
        purpose += "/" + "-".join(map(str, topologies))
    scenarios = {}
    for weather in weather_scenarios:
        label = f"[{stage}] Measured flight | {weather}"
        if progress:
            announce(label)
        links = _links(gnodes, hnodes, syst, topologies)
        _channel(links, syst, weather, results_dir, purpose, workers, progress, progress_label=label)
        for topology, scenario in _select_topologies(gnodes, hnodes, links, syst, topologies, seed):
            scenarios[topology, weather] = scenario
    return scenarios


def generate_training_trajectories(*, dates=TRAINING_DATES, results_dir=RESULTS, syst=None,
                                   progress=True, output_file=None):
    """Generate and save one reference station-keeping trajectory per ERA5 date."""
    syst = make_system() if syst is None else syst
    results_dir = Path(results_dir)
    trajectories = {}
    for date in dict.fromkeys(dates):
        trajectories[date] = station_keeping_trajectory(
            date, syst, cache_dir=results_dir / "cache" / "era5", progress=progress,
        )
    destination = (results_dir / "stratoq" / "training" / "trajectories.npz"
                   if output_file is None else Path(output_file))
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **{date: np.asarray(trace) for date, trace in trajectories.items()})
    return trajectories


def init_setup_training_online(
    *, dates=TRAINING_DATES, topologies=TOPOLOGIES, results_dir=RESULTS,
    workers=DEFAULT_WORKERS, seed=_EXECUTION["seed"], syst=None, progress=True, trajectories=None,
):
    """Shift each date's reference trajectory to every HAP's configured start."""
    syst = make_system() if syst is None else syst
    if trajectories is None:
        trajectories = generate_training_trajectories(
            dates=dates, results_dir=results_dir, syst=syst, progress=progress,
        )
    scenarios = {}
    topologies = tuple(sorted(set(topologies)))
    for date_index, (date, trajectory) in enumerate(trajectories.items()):
        label = f"[Training channels] {date} trajectory | Clear Sky"
        if progress:
            announce(label)
        gnodes, hnodes = network_topology(syst=syst)
        apply_trajectory(hnodes, *trajectory)
        links = _links(gnodes, hnodes, syst)
        _channel(links, syst, "Clear Sky", results_dir, f"training/{date}", workers, progress,
                 progress_label=label)
        for topology, scenario in _select_topologies(gnodes, hnodes, links, syst, topologies, seed + date_index):
            scenarios[topology, date] = scenario
    return scenarios, trajectories


# QKP analysis
def _qkp_network(syst):
    gnodes, hnodes = network_topology(syst=syst)
    gnodes = [gnodes[index] for index in _QKP["ground_station_indices"]]
    hnodes = [hnodes[_QKP["hap_index"]]]
    update_coordinates("stratotegic", hnodes, syst)
    links = _links(gnodes, hnodes, syst)
    return gnodes, links


def demand_envelopes(mean_demands_mbps=QKP_DEMANDS, *, seed=_EXECUTION["seed"]):
    """Minimum, median, and maximum daily demand in Mb/s for Figure 7."""
    syst = make_system()
    gnodes, _ = network_topology(syst=syst)
    envelopes = {}
    for amp, noise in DEMAND_PROFILES:
        profiles = np.asarray([
            generate_demands([gnodes[i] for i in _QKP["ground_station_indices"]], syst, mean_kbps=mean * 1e3, amp=amp,
                             noise_std=noise, seed=seed + index)[0].K_REQ
            for index, mean in enumerate(mean_demands_mbps)
        ]) / 1e6
        envelopes[amp, noise] = (
            profiles.min(axis=0), np.median(profiles, axis=0), profiles.max(axis=0),
        )
    return np.asarray(syst.T) * syst.THETA / 3600, envelopes


def run_qkp_analysis(
    mean_demands=QKP_DEMANDS, *, weather_scenarios=tuple(_QKP["weather"]),
    slot_minutes=QKP_SLOT_MINUTES, noise_runs=_QKP["noise_runs"], results_dir=RESULTS, workers=DEFAULT_WORKERS,
    seed=_EXECUTION["seed"], progress=True, archived_clear_geometry=_QKP["archived_clear_geometry"],
    multiplicative_noise=_QKP["multiplicative_noise"],
):
    """Measure QKP gain and peak storage for the Timmins–Iroquois Falls path."""
    mean_demands = tuple(mean_demands)
    if not mean_demands or noise_runs < 1:
        raise ValueError("Provide at least one mean demand and one noise run.")
    rows = []
    comparison_minutes = _QKP["comparison_slot_minutes"]
    cases = [(weather, comparison_minutes, DEMAND_PROFILES) for weather in weather_scenarios]
    cases += [("Clear Sky", minutes, (tuple(_QKP["slot_profile"]),))
              for minutes in slot_minutes if minutes != comparison_minutes]
    destination = Path(results_dir) / "qkp"
    destination.mkdir(parents=True, exist_ok=True)
    shortest_slots = {weather: min(minutes for name, minutes, _ in cases if name == weather)
                      for weather, _, _ in cases}
    path_rates = {}
    for weather, minutes, profiles in cases:
        syst = make_system(minutes * 60)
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
        for amp, noise in profiles:
            label = f"QKP | {weather}, {minutes} min, ({amp:g}, {noise:g})"
            trials = [(mean, sample) for mean in mean_demands
                      for sample in range(noise_runs if noise else 1)]
            requested = np.array([
                generate_demands(
                    gnodes, syst, mean_kbps=mean, amp=amp, noise_std=noise,
                    seed=seed + index, multiplicative_noise=multiplicative_noise,
                )[0].K_REQ
                for index, (mean, _) in enumerate(trials)
            ]) * syst.THETA
            totals = fixed_path_qkp_totals(
                capacities, tqdm(requested, desc=label, disable=not progress),
            )
            for (needed, served, direct, peak, inventory), (mean, sample) in zip(totals, trials, strict=True):
                rows.append(dict(
                    weather=weather, amp=amp, noise=noise, mean_kbps=mean,
                    slot_minutes=minutes, sample=sample, requested_keys=needed / 1e3,
                    served_keys=served / 1e3, served_no_qkp=direct / 1e3,
                    peak_stored_keys=peak / 1e3, peak_pool_keys=inventory / 1e3,
                ))
            pd.DataFrame(rows).to_csv(destination / "runs.csv", index=False)
    return rows
