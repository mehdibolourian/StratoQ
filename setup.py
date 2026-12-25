"""Network and channel inputs for the paper's experiments."""

from pathlib import Path

import numpy as np
from runs import announce, atomic_output

from channel import QKDWeatherModel, populate_key_rates, set_link_active_by_zenith
from data import gs, hap, link, system
from mobility import TRAINING_DATES, apply_trajectory, station_keeping_trajectory, update_coordinates

from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR

_NETWORK = CONFIG["network"]
_EXECUTION = CONFIG["execution"]
RESULTS = RESULTS_DIR
BBOX = CONFIG["mobility"]["weather_bounds"]
SLOT_SECONDS = _NETWORK["slot_seconds"]
DAY_SECONDS = _NETWORK["horizon_seconds"]
WEATHER_SCENARIOS = tuple(CONFIG["mobility"]["weather_scenarios"])
TOPOLOGIES = tuple(_NETWORK["topologies"])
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
    stage="Secret-key rates",
):
    """Build the Figure 11 inputs on the real HAP trajectory of Figure 3a."""
    syst = make_system() if syst is None else syst
    gnodes, hnodes = network_topology(syst=syst)
    update_coordinates("stratotegic", hnodes, syst)
    topologies = tuple(sorted(set(topologies)))
    purpose = "evaluation"
    if 1 not in topologies:
        purpose += "/" + "-".join(map(str, topologies))
    scenarios = {}
    for weather in weather_scenarios:
        label = f"[{stage}] {weather}"
        if progress:
            announce(label)
        links = _links(gnodes, hnodes, syst, topologies)
        _channel(links, syst, weather, results_dir, purpose, workers, progress, progress_label=label)
        for topology, scenario in _select_topologies(gnodes, hnodes, links, syst, topologies, seed):
            scenarios[topology, weather] = scenario
    return scenarios


def generate_training_trajectories(*, dates=TRAINING_DATES, results_dir=RESULTS, syst=None,
                                   progress=True, output_file=None, resume=True):
    """Generate and save one reference station-keeping trajectory per ERA5 date."""
    syst = make_system() if syst is None else syst
    results_dir = Path(results_dir)
    destination = (results_dir / "stratoq" / "training" / "trajectories.npz"
                   if output_file is None else Path(output_file))
    dates = tuple(dict.fromkeys(dates))
    trajectories = {}
    if resume and destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            trajectories = {date: saved[date] for date in dates if date in saved}
        if any(trace.shape != (3, len(syst.T)) for trace in trajectories.values()):
            raise ValueError("Saved trajectories have a different length. Restart with mode='redo'.")
    for date in dates:
        if date in trajectories:
            if progress:
                announce(f"[Training trajectories] Reusing {date}")
            continue
        trajectories[date] = station_keeping_trajectory(
            date, syst, cache_dir=results_dir / "cache" / "era5", progress=progress,
        )
        with atomic_output(destination) as file:
            np.savez_compressed(file, **trajectories)
    return trajectories


def init_setup_training_online(
    *, dates=TRAINING_DATES, topologies=TOPOLOGIES, results_dir=RESULTS,
    workers=DEFAULT_WORKERS, seed=_EXECUTION["seed"], syst=None, progress=True, trajectories=None,
    weather_scenarios=WEATHER_SCENARIOS, purpose="training",
):
    """Pair each simulated trajectory with each evaluation weather condition."""
    syst = make_system() if syst is None else syst
    if trajectories is None:
        trajectories = generate_training_trajectories(
            dates=dates, results_dir=results_dir, syst=syst, progress=progress,
        )
    scenarios = {}
    topologies = tuple(sorted(set(topologies)))
    weather_scenarios = tuple(weather_scenarios)
    if not weather_scenarios or len(set(weather_scenarios)) != len(weather_scenarios):
        raise ValueError("Specify at least one weather condition and avoid duplicates.")
    for date_index, (date, trajectory) in enumerate(trajectories.items()):
        gnodes, hnodes = network_topology(syst=syst)
        apply_trajectory(hnodes, *trajectory)
        for weather in weather_scenarios:
            label = f"[{purpose.capitalize()} channels] trajectory {date} | weather {weather}"
            if progress:
                announce(label)
            # Each channel calculation writes K_MAX into its own links.
            links = _links(gnodes, hnodes, syst, topologies)
            _channel(links, syst, weather, results_dir, f"{purpose}/{date}", workers, progress,
                     progress_label=label)
            for topology, scenario in _select_topologies(gnodes, hnodes, links, syst, topologies, seed + date_index):
                scenarios[topology, date, weather] = scenario
    return scenarios, trajectories


