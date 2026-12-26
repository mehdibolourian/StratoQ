from hashlib import sha256
from itertools import cycle, islice
from pathlib import Path
from shutil import copyfile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import numpy as np
import pandas as pd
from runs import announce, atomic_output, read_rows, tqdm, write_rows


from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR

_ZENITH = CONFIG["zenith"]
_NETWORK = CONFIG["network"]
_CHANNEL = CONFIG["channel"]
_TRAJECTORY = CONFIG["trajectory_figure"]
_GRANULARITY = CONFIG["slot_granularity"]
_QKP = CONFIG["qkp"]
_TRAINING = CONFIG["training"]
FIGURES = RESULTS_DIR / "figures"
_STYLE = {'font.family': 'DejaVu Serif', 'pdf.fonttype': 42, 'ps.fonttype': 42}
_PROFILES = tuple(map(tuple, _QKP["profiles"]))

__all__ = [
    'plot_all_zenith_figures', 'plot_real_trajectory', 'plot_connectivity_graph_3d',
    'plot_planning_curve', 'plot_connectivity_graph_planning', 'plot_flight_test',
    'plot_demand_profiles', 'plot_slot_granularity', 'plot_qkp_analysis',
    'plot_training_trajectories', 'plot_training', 'plot_study', 'compare_policies', 'checkpoints', 'plot_stratoq_evaluation',
]


def _save(fig, output_dir, filename, show, pad=0.01, *, extra_artists=None):
    file = Path(output_dir) / filename
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, transparent=True, bbox_inches='tight', pad_inches=pad, dpi=300,
                bbox_extra_artists=extra_artists)
    if show:
        plt.show()
    plt.close(fig)
    return file


# Figure 2 — Zenith angle


def _zenith_sample(task):
    from balloon_qnet import transmittance_simulation as ts

    zenith, height, direction, corrections, params, weather = task
    return ts.channel_theory_zenith(direction, _NETWORK["ground_altitude_km"], height, zenith, corrections, params, weather=weather)


def _channel_curves(tasks, workers, description, data_dir):
    from jobs import channel_samples

    checkpoint = None
    if data_dir is not None:
        key = sha256(repr((tasks, _CHANNEL, _NETWORK["ground_altitude_km"])).encode()).hexdigest()
        checkpoint = Path(data_dir) / f"efficiencies.{key}.partial"
    if workers is None:
        workers = 1
    return channel_samples(tasks, _zenith_sample, workers, description, checkpoint)


def _saved_curve(data_dir, filename, column, grid):
    if data_dir is None:
        return None
    path = Path(data_dir) / filename
    if path.is_file() and (path.parent / "run.json").is_file():
        try:
            frame = pd.read_csv(path, float_precision="round_trip")
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            return None
        if column in frame and np.array_equal(frame[column], grid) and not frame.isna().any().any():
            announce(f"Reusing {filename}")
            return frame


def _save_curve(data_dir, filename, frame):
    with atomic_output(Path(data_dir) / filename, "w") as stream:
        frame.to_csv(stream, index=False)
    for file in Path(data_dir).glob("efficiencies.*.partial*"):
        file.unlink(missing_ok=True)


def _band(ax, x, a, b, label, color, hatch, alpha, floor, linewidth=None):
    upper = np.maximum(a, b)
    lower = np.maximum(floor, np.minimum(a, b))
    ax.fill_between(x, lower, upper, where=upper >= floor, label=label, facecolor=color,
                    edgecolor='black', hatch=hatch, alpha=alpha, linewidth=linewidth)


@mpl.rc_context(_STYLE)
def plot_all_zenith_figures(
    z_min=_ZENITH["min_deg"], z_max=_ZENITH["max_deg"], z_step=_ZENITH["step_deg"],
    hap_altitude_km=_NETWORK["hap_altitude_km"], leo_altitude_km=_NETWORK["leo_altitude_km"],
    params_calm=None, params_turbulent=None, params_weather=None, direction=_ZENITH["direction"],
    n_correction=_ZENITH["corrections"], skr_floor=_ZENITH["skr_floor_kbps"],
    bound=_CHANNEL["bound"], y_limits=None, *, fog_visibility_km=_ZENITH["fog_visibility_km"],
    output_dir=FIGURES, show=True, workers=DEFAULT_WORKERS, data_dir=None,
):
    """Plot Figure 2 with (light, dense) fog visibility in km."""
    from balloon_qnet import transmittance_simulation as ts

    calm = {**ts.params, **(params_calm or {})}
    windy = {**calm, **_CHANNEL["windy"], **(params_turbulent or {})}
    weather_params = {**calm, **(params_weather or {})}
    bound = bound.upper()
    angles = np.arange(z_min, z_max + z_step / 2, z_step)
    fog_scenarios = [
        ts.resolve_weather_scenario(name, visibility_km=visibility)
        for name, visibility in zip(('light_fog', 'dense_fog'), fog_visibility_km, strict=True)
    ]
    configurations = [
        (hap_altitude_km, calm, 'clear'), (hap_altitude_km, windy, 'clear'),
        (leo_altitude_km, calm, 'clear'), (leo_altitude_km, windy, 'clear'),
        *((hap_altitude_km, weather_params, weather) for weather in (
            *fog_scenarios, 'thin_cloud', 'dense_cloud',
            'light_rain', 'heavy_rain', 'light_snow', 'heavy_snow',
        )),
    ]
    names = ("hap_clear", "hap_windy", "leo_clear", "leo_windy", "light_fog", "dense_fog",
             "thin_cloud", "dense_cloud", "light_rain", "heavy_rain", "light_snow", "heavy_snow")
    saved = _saved_curve(data_dir, "skr_kbps.csv", "zenith_deg", angles)
    if saved is not None:
        curves = saved[list(names)].to_numpy().T
        fiber = saved[["fiber_low_loss", "fiber_high_loss"]].to_numpy().T
        geo = saved["geometric"].to_numpy()
    else:
        tasks = [(z, h, direction, n_correction, p, w) for h, p, w in configurations for z in angles]
        efficiencies = _channel_curves(tasks, workers, 'Zenith-angle channel quality', data_dir)
        curves = np.array([ts.skr_from_eta(eta, bound=bound) * 1e-3 for eta in efficiencies])
        curves = curves.reshape(-1, len(angles))
        ranges = np.array([ts.slant_range(_NETWORK["ground_altitude_km"], hap_altitude_km, z) for z in angles])
        ground_projection = ranges * np.sin(np.deg2rad(angles))
        fiber = np.array([
            [ts.skr_from_eta(10 ** (-loss / 10), bound=bound) * 1e-3 for loss in losses]
            for attenuation in _ZENITH["fiber_attenuation_db_km"]
            for losses in (attenuation * ground_projection + _ZENITH["fiber_fixed_loss_db"],)
        ])
        geo = np.array([
            ts.skr_from_eta(ts.geometric_eta(distance, calm, direction=direction), bound=bound) * 1e-3
            for distance in ranges
        ])
        if data_dir is not None:
            frame = pd.DataFrame({"zenith_deg": angles, **dict(zip(names, curves)), "fiber_low_loss": fiber[0],
                                  "fiber_high_loss": fiber[1], "geometric": geo})
            _save_curve(data_dir, "skr_kbps.csv", frame)
    groups = [
        ('clear_sky', ((fiber, 'Fiber', 'lightcoral', 'o', 0.65, None),
                       (curves[0:2], 'HAP-Clear', 'lightblue', '.', 0.70, None),
                       (curves[2:4], 'LEOSat-Clear', 'lightgreen', '*', 0.60, 3))),
        ('fog_cloud', ((curves[4:6], 'HAP-Fog', 'khaki', '//', 0.70, None),
                       (curves[6:8], 'HAP-Cloud', 'plum', 'x', 0.65, None))),
        ('rain_snow', ((curves[8:10], 'HAP-Rain', 'lightskyblue', '.', 0.70, None),
                       (curves[10:12], 'HAP-Snow', 'lightgray', '\\\\', 0.70, None))),
    ]
    files = []
    for prefix, bands in groups:
        fig, ax = plt.subplots(figsize=(3, 2.5))
        for values, label, color, hatch, alpha, linewidth in bands:
            _band(ax, angles, *values, label, color, hatch, alpha, skr_floor, linewidth)
        if prefix == 'clear_sky':
            ax.plot(angles, np.where(geo >= skr_floor, geo, np.nan), color='black', marker='^',
                    markevery=max(1, int(15 / z_step)), linewidth=1.4, label='HAP-Geo')
            ax.axhline(skr_floor, linestyle=':', color='black', linewidth=0.9, alpha=0.8)
        ax.set(xlim=(z_min, z_max), xlabel='Zenith Angle (deg)', ylabel=f'SKR {bound} Bound (kbps)')
        if prefix != 'clear_sky' and bound == 'DW':
            ax.set_ylim(*(y_limits or _ZENITH["dw_y_limits_kbps"]))
        ax.grid(True, which='both', alpha=0.28)
        ax.legend(fontsize=9, frameon=True, loc='center right' if prefix == 'clear_sky' else 'upper right')
        fig.tight_layout()
        files.append(_save(fig, output_dir, f'{prefix}_zenith_{bound.lower()}.pdf', show))
    return tuple(files)


# Figure 3 — Real trajectory


def _trajectory_cylinder(ax, longitude, latitude, height, radius=0.65, alpha=0.05):
    theta, z = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, height, 40))
    ax.plot_surface(longitude + radius * np.cos(theta), latitude + radius * np.sin(theta),
                    z, color='blue', alpha=alpha, linewidth=0, shade=False)


@mpl.rc_context(_STYLE)
def plot_connectivity_graph_3d(
    gnodes, hnodes, links, t=0, cyl_radius=0.65, cyl_alpha=0.05, *, output_dir=FIGURES, show=True,
):
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(projection='3d')
    positions = {}
    for ground in gnodes:
        pos = ground.lg, ground.la, 0.0
        positions[id(ground)] = pos
        ax.scatter(*pos, color='skyblue', marker='^', s=120, zorder=5)
        ax.text(pos[0] - 0.05, pos[1] - 0.05, pos[2], ground.tag, fontsize=14)
    for platform in hnodes:
        pos = platform.lg[t], platform.la[t], platform.H[t]
        positions[id(platform)] = pos
        ax.scatter(*pos, color='red', s=10, zorder=6)
        ax.text(pos[0] - 0.05, pos[1] - 0.05, pos[2], platform.tag, fontsize=14)
        ax.plot(platform.lg, platform.la, platform.H, color='red', linewidth=1, alpha=0.8)
    plotted = set()
    for link in links:
        edge = frozenset((id(link.n1), id(link.n2)))
        if edge not in plotted:
            plotted.add(edge)
            ax.plot(*zip(positions[id(link.n1)], positions[id(link.n2)]), color='gray',
                    linestyle='--', linewidth=0.6, alpha=0.6)
    lons, lats, _ = np.asarray(list(positions.values())).T
    height = max(max(platform.H) for platform in hnodes)
    _trajectory_cylinder(ax, lons.mean(), lats.mean(), height, cyl_radius, cyl_alpha)
    ax.set_xlim(lons.min() - cyl_radius, lons.max() + cyl_radius)
    ax.set_ylim(lats.min() - cyl_radius, lats.max() + cyl_radius)
    ax.set_zlim(0, height * 1.05)
    ax.set_xticks(np.linspace(*ax.get_xlim(), 4))
    ax.set_yticks(np.linspace(*ax.get_ylim(), 4))
    ax.set_xlabel('Longitude', fontsize=14)
    ax.set_ylabel('Latitude', fontsize=14)
    ax.set_zlabel('Altitude (km)', fontsize=14)
    ax.tick_params(labelsize=10)
    ax.view_init(elev=15, azim=135)
    fig.tight_layout()
    return _save(fig, output_dir, 'hap_qkd_trajectory_3d.pdf', show)


def _flight_samples(seconds, trace):
    from mobility import load_flight_trajectory

    if trace is None:
        return load_flight_trajectory(seconds)
    return load_flight_trajectory(seconds, file=trace)


def _flight_geometry(longitude, latitude, altitude):
    radius = _NETWORK["earth_radius_km"]
    lon, lat = np.deg2rad(longitude), np.deg2rad(latitude)
    earth_vectors = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    horizontal = (radius + altitude) * np.linalg.norm(np.cross(earth_vectors, earth_vectors[0]), axis=1)
    vertical = (radius + altitude) * (earth_vectors @ earth_vectors[0]) - radius
    return np.hypot(horizontal, vertical), np.degrees(np.arctan2(horizontal, vertical))


@mpl.rc_context(_STYLE)
def plot_real_trajectory(trace=None, *, output_dir=FIGURES, show=True, workers=DEFAULT_WORKERS,
                         sample_seconds=_TRAJECTORY["sample_seconds"], data_dir=None):
    from types import SimpleNamespace

    from balloon_qnet import transmittance_simulation as ts

    seconds = np.arange(0, _NETWORK["horizon_seconds"] + 1, sample_seconds)
    longitude, latitude, altitude = _flight_samples(seconds, trace)
    ground = SimpleNamespace(lg=longitude[0], la=latitude[0], tag='GS')
    platform = SimpleNamespace(lg=longitude, la=latitude, H=altitude, tag='HAP')
    path = SimpleNamespace(n1=ground, n2=platform)
    flight = plot_connectivity_graph_3d([ground], [platform], [path], output_dir=output_dir, show=show)
    distance, zenith = _flight_geometry(longitude, latitude, altitude)
    times = seconds / 3600

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot(times, distance, color='purple', marker='o', markevery=40)
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Distance (km)', fontsize=12)
    ax.grid(True)
    distance_file = _save(fig, output_dir, 'distance_strato.pdf', show)

    saved = _saved_curve(data_dir, "trajectory.csv", "seconds", seconds)
    if saved is not None:
        dw, plob = saved["dw_mbps"], saved["plob_mbps"]
    else:
        tasks = [(z, h, _TRAJECTORY['direction'], _TRAJECTORY['corrections'], ts.params, 'clear')
                 for h, z in zip(altitude, zenith)]
        efficiencies = _channel_curves(tasks, workers, 'Real-trajectory channel quality', data_dir)
        dw, plob = ([ts.skr_from_eta(eta, bound=bound) * 1e-6 for eta in efficiencies]
                    for bound in ('DW', 'PLOB'))
        if data_dir is not None:
            frame = pd.DataFrame(dict(seconds=seconds, longitude=longitude, latitude=latitude, altitude_km=altitude,
                                      distance_km=distance, zenith_deg=zenith, dw_mbps=dw, plob_mbps=plob))
            _save_curve(data_dir, "trajectory.csv", frame)
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot(times, dw, color='blue', marker='o', markevery=40, label='DW')
    ax.plot(times, plob, color='green', marker='h', markevery=40, label='PLOB')
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('SKR (Mbps)', fontsize=12)
    ax.grid(True)
    ax.legend(fontsize=12)
    return flight, distance_file, _save(fig, output_dir, 'skr_strato.pdf', show)


# Figure 4 — Flight planning


@mpl.rc_context(_STYLE)
def plot_planning_curve(
    hap_list, y_kmeans, y_greedy, y_hex, y_mip_btl, y_mip_avg, y_random_btl, y_random_avg,
    ylabel, ylim, filename, legend_loc='lower right', *, output_dir=FIGURES, show=True,
):
    fig, ax = plt.subplots(figsize=(4, 3))
    markevery = max(1, len(hap_list) // 6)
    ax.fill_between(hap_list, np.minimum(y_random_btl, y_random_avg),
                    np.maximum(y_random_btl, y_random_avg), alpha=0.3, label='Random', zorder=1)
    for series, label, marker, width, z in (
        (y_kmeans, 'K-means', 'o', 3, 2), (y_greedy, 'Greedy', '^', 3, 2),
        (y_hex, 'Honeycomb', '*', 1.6, 2), (y_mip_btl, 'MIP-$g1$', 'v', 1.6, 4),
        (y_mip_avg, 'MIP-$g2$', 'x', 1.6, 4),
    ):
        if series is not None:
            ax.plot(hap_list, series, label=label, linestyle='-', marker=marker,
                    markevery=markevery, markersize=10, linewidth=width, zorder=z)
    ax.set_xlabel('# HAPs', fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set(yscale='log', ylim=ylim)
    ax.grid(True, which='major', linestyle='--', alpha=0.45)
    ax.grid(True, which='minor', linestyle=':', alpha=0.18)
    ax.tick_params(labelsize=15)
    ax.legend(ncol=2, columnspacing=0.4, handlelength=1.5, loc=legend_loc, fontsize=13,
              labelspacing=0.15, handletextpad=0.25, framealpha=0.55)
    return _save(fig, output_dir, filename, show, pad=0.04)


@mpl.rc_context(_STYLE)
def plot_connectivity_graph_planning(
    gnodes, hnodes, links=None, planned_lons=None, planned_lats=None, planned_labels=None, alg='', *,
    output_dir=FIGURES, show=True,
):
    fig, ax = plt.subplots(figsize=(4, 3))
    for ground in gnodes:
        ax.scatter(ground.lg, ground.la, color='skyblue', s=80, zorder=5, marker='^')
        ax.text(ground.lg - 0.22, ground.la + 0.04, ground.tag, fontsize=11)
    lons = [g.lg for g in gnodes] + [platform.lg[0] for platform in hnodes]
    lats = [g.la for g in gnodes] + [platform.la[0] for platform in hnodes]
    ax.set_xlabel('Longitude', fontsize=16)
    ax.set_ylabel('Latitude', fontsize=16)
    ax.set(xlim=(min(lons) - 0.2, max(lons) + 1.5), ylim=(min(lats) - 0.2, max(lats) + 0.2))
    ax.tick_params(labelsize=15)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [Line2D([], [], marker=marker, color=color, linestyle='None', markersize=6, label=label)
               for marker, color, label in (('^', 'skyblue', 'GS'), ('o', 'red', 'HAP'))]
    ax.legend(handles=handles, loc='lower center', handlelength=1, fontsize=13,
              labelspacing=0, handletextpad=0, framealpha=0.85)
    ax.grid(True, alpha=0.3)
    trajectories = (zip(planned_lons, planned_lats) if planned_lons is not None and planned_lats is not None
                    else ((platform.lg, platform.la) for platform in hnodes))
    for lon, lat in trajectories:
        if len(lon) and len(lat):
            ax.plot(lon, lat, color='red', linewidth=1.1, alpha=1)
            ax.scatter(lon[0], lat[0], color='red', s=5, marker='o', zorder=6)
    zoom = hnodes[0]
    inset = inset_axes(ax, width='35%', height='35%', loc='lower right', borderpad=0.5)
    inset.plot(zoom.lg, zoom.la, color='red', linewidth=1.1)
    inset.scatter(zoom.lg[0], zoom.la[0], color='red', s=2, zorder=5)
    margin = 0.01
    inset.set(xlim=(min(zoom.lg) - margin, max(zoom.lg) + margin),
              ylim=(min(zoom.la) - margin, max(zoom.la) + margin), xticks=[], yticks=[])
    inset.grid(True, alpha=0.3)
    mark_inset(ax, inset, loc1=2, loc2=4, fc='none', ec='0.5')
    suffix = f'_{alg}' if alg else ''
    return _save(fig, output_dir, f'hap_qkd_network_{len(hnodes)}{suffix}.pdf', show, pad=0.04)


# Figure 5 — Flight test


@mpl.rc_context(_STYLE)
def plot_flight_test(csv_file, *, output_dir=FIGURES, show=True):
    flight = pd.read_csv(csv_file)
    lon = flight['Longitude'].to_numpy() + 360
    lat = flight['Latitude'].to_numpy()
    alt = flight['Altitude'].astype(str).str.replace(',', '', regex=False).astype(float).to_numpy() * 0.0003048
    apex = int(np.argmax(alt))
    fig = plt.figure(figsize=(3, 4))
    ax = fig.add_subplot(projection='3d')
    ax.view_init(elev=15, azim=225)
    ax.plot(lon, lat, alt, linewidth=1.5, color='red')
    ax.set(xlabel='Longitude', ylabel='Latitude', zlabel='Altitude (km)')
    indices = [0, apex, len(flight) - 1]
    ax.scatter(lon[indices], lat[indices], alt[indices], s=60, marker='o', color='red')
    ax.text(lon[0] - 0.1, lat[0] - 0.1, alt[0], 'North Bay-YYB\n8:30 AM', fontsize=10)
    ax.text(lon[apex] - 0.05, lat[apex] - 0.05, alt[apex], '9:29 AM', fontsize=10)
    ax.text(lon[-1] + 0.5, lat[-1] + 0.5, alt[-1] - 5, "Barry's Bay\n9:51 AM", fontsize=10)
    fig.tight_layout()
    return _save(fig, output_dir, 'flight_data_3d.svg', show)


# Figures 7–9 — Demand profiles, slot granularity and QKP


@mpl.rc_context(_STYLE)
def plot_demand_profiles(time_hours, envelopes, *, output_dir=FIGURES, show=True):
    count = len(envelopes)
    fig, axes = plt.subplots(1, count, figsize=(3.25 * count, 2.5), sharey=True, squeeze=False)
    for ax, (amp, noise) in zip(axes[0], envelopes):
        low, median, high = envelopes[amp, noise]
        ax.fill_between(time_hours, low, high, alpha=0.3)
        ax.plot(time_hours, median, linewidth=2)
        ax.set_title(f'amp.={amp}, noise={noise}', fontsize=14)
        ax.set_xlim(0, 24)
        ax.set_xticks([6, 12, 18], ['6AM', '12PM', '6PM'], fontsize=14)
        ax.tick_params(axis='y', labelsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)
    fig.supxlabel('Time of the Day', fontsize=16, y=0.01)
    fig.supylabel('SKR Demand (Mbps)', fontsize=16, x=0.02)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.22, top=0.87, wspace=0.1)
    return _save(fig, output_dir, 'demand_envelope_new.pdf', show, pad=0.001)


@mpl.rc_context(_STYLE)
def plot_slot_granularity(trace=None, *, output_dir=FIGURES, show=True, data_dir=None):
    from mobility import slot_granularity_drift

    slot_lengths = np.arange(1, _GRANULARITY["max_seconds"])
    fields = ("slot_seconds", "max_relative_drift", "mean_relative_drift", "max_angular_drift", "mean_angular_drift")
    path = Path(data_dir) / "slot_drift.csv" if data_dir is not None else None
    saved = {}
    if path is not None:
        saved = {row["slot_seconds"]: row for row in read_rows(path, fields)}
        write_rows(path, fields, saved.values())
    missing = [slot for slot in slot_lengths if slot not in saved]
    with tqdm(total=len(slot_lengths), initial=len(slot_lengths)-len(missing), desc="Slot granularity") as bar:
        def save(slot, relative, angular):
            row = dict(zip(fields, (slot, *relative, *angular)))
            if path is not None:
                write_rows(path, fields, [row], append=True)
            saved[slot] = row
            bar.update()

        if missing:
            slot_granularity_drift(missing, on_result=save, **({} if trace is None else {"file": trace}))
    rows = [saved[slot] for slot in slot_lengths]
    if path is not None:
        write_rows(path, fields, rows)
    values = np.asarray([[row[key] for key in fields[1:]] for row in rows])
    relative_drift, angular_drift = values[:, :2], values[:, 2:]
    files = []
    for values, threshold, label, linestyle, ylabel, name in (
        (relative_drift, _GRANULARITY["relative_drift_threshold_percent"], 'Quasi-Static\nThreshold', '--', 'Relative Drift (%)', 'slot_relative_drift'),
        (angular_drift, _GRANULARITY["capture_range_deg"], 'Capture Range\n(50% FoV)', ':', 'Angular Drift (deg)', 'slot_angular_drift'),
    ):
        fig, ax = plt.subplots(figsize=(4, 3))
        for column, color, marker, curve_label in (
            (0, 'navy', 'o', 'Maximum Drift'), (1, 'darkgreen', '^', 'Mean Drift'),
        ):
            ax.plot(slot_lengths / 60, values[:, column], color=color, marker=marker, markevery=100,
                    markersize=_GRANULARITY["marker_size_pt"], linewidth=1.5, label=curve_label)
        ax.axhline(threshold, color='black', linestyle=linestyle, label=label,
                   alpha=0.7 if linestyle == '--' else 1.0)
        ax.set_xlabel('T (min)', fontsize=15)
        ax.set_ylabel(ylabel, fontsize=15)
        ax.tick_params(labelsize=14)
        ax.grid(True, which='both', linestyle=':', alpha=0.5)
        ax.legend(ncol=1, columnspacing=0.2, handlelength=1.2, fontsize=13,
                  labelspacing=0.1, handletextpad=0.1)
        fig.tight_layout()
        files.append(_save(fig, output_dir, f'{name}.pdf', show))
    return tuple(files)


def _qkp_style(ax, ylabel, k_bar=True):
    ax.set(xlabel=r'$\bar{K}$ (kbps)' if k_bar else 'Mean SKR Demand (kbps)', ylabel=ylabel)
    ax.grid(True, linestyle='--', alpha=0.4)


@mpl.rc_context(_STYLE)
def plot_qkp_analysis(runs, *, slot_profile=tuple(_QKP["slot_profile"]), output_dir=FIGURES, show=True):
    runs = pd.DataFrame(runs)
    if runs.empty:
        return ()
    slots = runs[runs['slot_minutes'] == _QKP["comparison_slot_minutes"]]
    clear_sky = 'Clear Sky'
    real_weather = [name for name in slots['weather'].unique() if name != clear_sky]
    grouped = slots.groupby(['weather', 'amp', 'noise', 'mean_kbps'])[
        ['served_keys', 'served_no_qkp', 'peak_stored_keys']
    ].mean()

    gain_fig, gain_ax = plt.subplots(figsize=(3, 3))
    storage_fig, storage_ax = plt.subplots(figsize=(3, 3))
    _qkp_style(gain_ax, 'Served Secret Key Gain (%)')
    _qkp_style(storage_ax, 'Peak Total Stored Key (Mb)')
    inset = inset_axes(gain_ax, width='50%', height='39%', loc='upper right', borderpad=0.8)
    weather_colors = {
        clear_sky: mpl.colormaps['Blues'](np.linspace(0.46, 0.90, len(_PROFILES))),
        **{name: mpl.colormaps['Oranges'](np.linspace(0.40, 0.88, len(_PROFILES))) for name in real_weather},
    }
    marks = tuple(islice(cycle(('o', 's', '^', '*')), len(_PROFILES)))
    plotted_weather = []
    for weather, colors in weather_colors.items():
        for (amp, noise), color, mark in zip(_PROFILES, colors, marks):
            if (weather, amp, noise) not in grouped.index.droplevel('mean_kbps'):
                continue
            results = grouped.loc[(weather, amp, noise)]
            demand = results.index.to_numpy()
            baseline = results['served_no_qkp'].to_numpy()
            added = results['served_keys'].to_numpy() - baseline
            gain = np.divide(100 * added, baseline, out=np.full_like(added, np.nan), where=baseline > 0)
            style = {'color': color, 'marker': mark, 'markevery': max(1, len(demand) // 6)}
            gain_ax.plot(demand, gain, **style)
            if weather == clear_sky:
                inset.plot(demand, gain, linewidth=0.9, **style)
            storage_ax.plot(demand, results['peak_stored_keys'] * 1e-3, **style)
        if weather in slots['weather'].values:
            plotted_weather.append(weather)
    inset.set(xlim=(75, 205), ylim=(-4, 15))
    left, right = gain_ax.get_xlim()
    bottom, top = gain_ax.get_ylim()
    gain_ax.set(xlim=(min(-10, left), max(310, right)), ylim=(min(-4, bottom), max(90, top)))
    inset.grid(True, linestyle=':', alpha=0.3)
    mark_inset(gain_ax, inset, loc1=2, loc2=4, fc='none', ec='0.5', alpha=0.55, linestyle=':')
    legend = [Patch(facecolor=weather_colors[w][len(_PROFILES) // 2], edgecolor='0.5', label=w) for w in plotted_weather]
    legend += [Line2D([], [], color='gray', marker=mark, label=f'({amp:g}, {noise:g})')
               for (amp, noise), mark in zip(_PROFILES, marks)]
    storage_ax.legend(handles=legend, fontsize=9, loc='lower right', handletextpad=0.3, labelspacing=0.2)
    files = [
        _save(gain_fig, output_dir, 'qkp_gain.pdf', show, pad=0.08),
        _save(storage_fig, output_dir, 'qkp_storage.pdf', show, pad=0.08),
    ]

    amp, noise = slot_profile
    slots_sky = runs[(runs['weather'] == clear_sky) & (runs['amp'] == amp) & (runs['noise'] == noise)]
    by_duration = slots_sky.groupby(['slot_minutes', 'mean_kbps'])['peak_stored_keys'].mean()
    if by_duration.empty:
        return tuple(files)
    fig, ax = plt.subplots(figsize=(3, 3))
    _qkp_style(ax, 'Peak Total Stored Key (Mb)', k_bar=False)
    for duration, storage in by_duration.groupby(level=0):
        x = storage.index.get_level_values('mean_kbps').to_numpy()
        y = storage.to_numpy() * 1e-3
        line, = ax.plot(x, y)
        right = x[0] + 0.67 * (x[-1] - x[0])
        ax.text(right, np.interp(right, x, y), f'T={duration:g}min', color=line.get_color(),
                fontsize=9, fontweight='bold', va='bottom')
    files.append(_save(fig, output_dir, 'qkp_slot_granularity.pdf', show))
    return tuple(files)


# Figures 10–11 — StratoQ


@mpl.rc_context(_STYLE)
def plot_training_trajectories(trajectories, *, output_dir=FIGURES, show=True):
    if not trajectories:
        raise ValueError('At least one training trajectory is required.')
    mobility = CONFIG["mobility"]
    labels = mobility["training_trajectory_labels"]
    colors = mobility["training_trajectory_colors"]
    view = mobility["training_trajectory_figure"]
    dates = [date for date in colors if date in trajectories]
    dates.extend(date for date in trajectories if date not in colors)
    palette = {date: colors.get(date, f'C{index % 10}') for index, date in enumerate(dates)}
    center_lon, center_lat = np.asarray(trajectories[dates[0]])[:2, 0]
    radius_km = mobility["station_keeping_plot_radius_km"]
    radius_lat = radius_km / 111.0
    radius_lon = radius_lat / np.cos(np.radians(center_lat))
    theta = np.linspace(0, 2 * np.pi, 60)
    ring_lon = center_lon + radius_lon * np.cos(theta)
    ring_lat = center_lat + radius_lat * np.sin(theta)

    fig = plt.figure(figsize=(4, 3))
    ax = fig.add_subplot(projection='3d')
    for date in dates:
        longitude, latitude, altitude = np.asarray(trajectories[date])
        color = palette[date]
        ax.plot(longitude, latitude, altitude, linewidth=1.5, color=color)
        ax.plot(longitude, latitude, np.zeros_like(altitude), linewidth=0.8,
                alpha=0.55, linestyle='--', color=color)
        ax.plot(longitude, latitude, np.zeros_like(altitude), linewidth=0.8,
                alpha=0.3, color=color)
    height = view["height_km"]
    for z in (0.0, height):
        ax.plot(ring_lon, ring_lat, np.full_like(theta, z), color='gray',
                alpha=0.9, linestyle=':', linewidth=0.6)
    for lon, lat in zip(ring_lon[::10], ring_lat[::10]):
        ax.plot([lon, lon], [lat, lat], [0, height], color='gray',
                alpha=0.9, linestyle=':', linewidth=0.6)
    ax.set_xlabel('Longitude', fontsize=12, labelpad=-3)
    ax.set_ylabel('Latitude', fontsize=12, labelpad=-3)
    ax.set_zlabel('Altitude (km)', fontsize=12, labelpad=-6)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.tick_params(axis='both', labelsize=12, pad=-3)
    ax.tick_params(axis='z', pad=-2)
    ax.set_zlim(0, height)
    ax.view_init(elev=view["elevation_deg"], azim=view["azimuth_deg"])
    fig.tight_layout()
    path = _save(fig, output_dir, 'multi_date_hap_coordinates_3d.pdf', show, pad=0.04,
                 extra_artists=(ax.zaxis.label, *ax.zaxis.get_ticklabels()))
    copyfile(path, path.with_name('training_trajectories.pdf'))

    fig, ax = plt.subplots(figsize=(4, 3))
    for date in dates:
        longitude, latitude, _ = trajectories[date]
        ax.plot(longitude, latitude, color=palette[date], linewidth=1.8, label=labels.get(date, date))
    ax.plot(ring_lon, ring_lat,
            color='gray', linestyle='--', alpha=0.55, linewidth=1.2, label=f'{radius_km:g} km radius')
    ax.scatter(center_lon, center_lat, color='black', marker='^', s=35, label='Initial position')
    ax.set_xlabel('Longitude', fontsize=12, labelpad=0.5)
    ax.set_ylabel('Latitude', fontsize=12, labelpad=0.5)
    ax.tick_params(labelsize=10, pad=0.5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(0.5))
        axis.set_major_formatter('{x:.1f}')
    ax.set_aspect(1 / np.cos(np.radians(center_lat)))
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8, framealpha=0.85, handlelength=1.4, labelspacing=0.2)
    fig.tight_layout()
    _save(fig, output_dir, 'multi_date_hap_coordinates_2d.pdf', show, pad=0.04)
    return path.with_name('training_trajectories.pdf')


@mpl.rc_context(_STYLE)
def plot_training(folder, *, output_dir=FIGURES, window=_TRAINING["reward_average_window"],
                  width=3.5, height=2.65, font=8, line=1., show=True, scores=None, pooled=False):
    """Plot guided reward with validation or paired service from saved CSVs."""
    training = pd.read_csv(Path(folder) / "episodes.csv")
    with mpl.rc_context({**_STYLE, "font.size": font, "axes.linewidth": .55}):
        fig, (ax, val) = plt.subplots(2, 1, sharex=True, figsize=(width, height), layout="constrained")
        ax.plot(training.episode, training.reward.rolling(window, min_periods=1).mean(), lw=.82*line)
        ax.axhline(0, color=".35", ls="--", lw=.6)
        ax.set_ylabel("Mean reward")
        if scores is None:
            validation = checkpoints(folder).sort_values("episode")
            val.plot(validation.episode, validation.mean_pct, color="#086a75", label="Case mean", lw=line)
            val.plot(validation.episode, validation.pooled_pct, color="#c05a23", ls="--", label="Pooled", lw=line)
        else:
            suffix = "_pooled_pct" if pooled else "_pct"
            val.plot(scores.index, scores["stratoq" + suffix], color="#086a75", label="StratoQ", lw=line)
            val.plot(scores.index, scores["baseline" + suffix], color="#c05a23", ls="--", label="Service only", lw=line)
        val.set_ylabel("Keys served (%)")
        val.set_xlabel("Training episode")
        val.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.3), fontsize=font-.5, frameon=False)
        for panel in (ax, val):
            panel.grid(axis="y", lw=.45, color=".88")
            panel.tick_params(length=2, pad=2)
            panel.yaxis.set_major_locator(MaxNLocator(nbins=4))
        val.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))
        if training.episode.iloc[-1] >= 10000:
            val.xaxis.set_major_formatter(lambda x, _: f"{x/1000:g}k" if x else "0")
        fig.align_ylabels()
        file = Path(output_dir) / ("learning.pdf" if scores is None else "training_ablation.pdf")
        file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(file)
        if show:
            plt.show()
        plt.close(fig)
    return file


def checkpoints(folder, selection="mean"):
    """Rank checkpoints by validation performance without modifying saved models."""
    folder = Path(folder)
    frame = pd.read_csv(folder / "frozen.csv")
    frame["pct"] = 100 * frame.served_keys / frame.requested_keys
    by_episode = frame.groupby("episode")
    table = by_episode.pct.agg(cases="size", mean_pct="mean", worst_pct="min")
    table["pooled_pct"] = 100 * by_episode.served_keys.sum() / by_episode.requested_keys.sum()
    if "gap_best_pp" in frame and frame.gap_best_pp.notna().any():
        table["loss_cases"] = frame.gap_best_pp.lt(0).groupby(frame.episode).sum()
        table["mean_shortfall_pp"] = (-frame.gap_best_pp).clip(lower=0).groupby(frame.episode).mean()
    clear = frame[(frame.topology == 1) & (frame.weather == "Clear Sky") & (frame.mean_kbps < 10)]
    if len(clear):
        table["T1_clear_low_pct"] = clear.groupby("episode").pct.mean()
    retained = [int(p.stem[3:]) for p in (folder / "top").glob("ep_*.pt")]
    table["retained"] = table.index.isin(retained)
    metric = {"mean": "mean_pct", "pooled": "pooled_pct"}[selection]
    return table.reset_index().sort_values([metric, "episode"], ascending=[False, True])


def paired_service(main, baseline):
    """Require one-to-one validation cases and the same inputs at every checkpoint."""
    keys = ["episode", "topology", "weather", "mean_kbps"]
    identity = ["input_sha256", "active_demands", "slots", "slot_seconds", "trajectory", "seed"]
    frames = []
    for directory in (main, baseline):
        f = pd.read_csv(Path(directory) / "frozen.csv").set_index(keys, verify_integrity=True).sort_index()
        if f.empty or f[identity].isna().any().any():
            raise ValueError("Missing validation inputs.")
        if not np.isfinite(f[["requested_keys", "served_keys"]]).all().all() or (f.requested_keys <= 0).any():
            raise ValueError("Expected finite counts with positive requests.")
        if (f.served_keys < 0).any() or (f.served_keys > f.requested_keys * (1 + 1e-7)).any():
            raise ValueError("Invalid served count.")
        # All validation checkpoints must contain the same fixed set of inputs.
        groups = f.groupby(level=keys[1:])
        if (groups.size() != f.index.get_level_values("episode").nunique()).any() or (
                groups[identity + ["requested_keys"]].nunique() != 1).any().any():
            raise ValueError("Validation grid or input varies across episodes.")
        frames.append(f)
    a, b = frames
    if not a[identity].equals(b[identity]) or not np.allclose(a.requested_keys, b.requested_keys, rtol=1e-12, atol=0):
        raise ValueError("Validation episodes, scenarios or requests differ. Refusing an unpaired plot.")
    pairs = a[identity + ["requested_keys"]].copy()
    for name, f in (("stratoq", a), ("baseline", b)):
        pairs[name + "_bits"] = f.served_keys
        pairs[name + "_pct"] = 100 * f.served_keys / f.requested_keys
    pairs["gap_pp"] = pairs.stratoq_pct - pairs.baseline_pct
    return pairs.reset_index()


def plot_study(main, baseline, *, output_dir, width=3.5, height=2.65, font=8, line=1.0,
               window=200, pooled=False, case=None, show=True):
    """Export paired service, summary statistics and a single two-panel figure."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cases = paired_service(main, baseline)
    episodes = pd.read_csv(Path(main) / "episodes.csv")
    if episodes.episode.iloc[-1] != cases.episode.max():
        raise ValueError("The last guided episode has no matching validation.")
    if case is not None:
        topology, weather, mean = case
        cases = cases[(cases.topology == topology) & (cases.weather == weather)
                      & np.isclose(cases.mean_kbps, mean, atol=1e-9, rtol=0)]
        if cases.empty:
            raise ValueError("Choose a topology, weather and mean present in frozen.csv.")
    groups = cases.groupby("episode")
    scores = groups[["stratoq_pct", "baseline_pct", "gap_pp"]].mean()
    scores["instances"] = groups.size()
    for method in ("stratoq", "baseline"):
        scores[method + "_pooled_pct"] = 100 * groups[method + "_bits"].sum() / groups.requested_keys.sum()
    scores["pooled_gap_pp"] = scores.stratoq_pooled_pct - scores.baseline_pooled_pct
    cases.to_csv(directory / "validation_pairs.csv", index=False)
    scores.to_csv(directory / "service_progress.csv")
    plot_training(main, output_dir=directory, width=width, height=height, font=font, line=line,
                  window=window, scores=scores, pooled=pooled, show=show)
    return scores


def compare_policies(main, baseline, *, output_dir=FIGURES):
    """Pair measured-flight cases on the original time grid, excluding failed solves."""
    keys = ["topology", "weather", "mean_kbps"]
    frames = []
    for run in (main, baseline):
        frame = pd.read_csv(Path(run) / "stratoq" / "evaluation" / "runs.csv")
        frames.append(frame.set_index(keys, verify_integrity=True).sort_index())
    a, b = frames
    inputs = ["input_sha256", "requested_keys", "slots", "slot_seconds", "demand_count"]
    if a.empty or a[inputs].isna().any().any() or not a[inputs].equals(b[inputs]) or (a.requested_keys <= 0).any():
        raise ValueError("Measured-flight inputs differ or are incomplete.")
    service = a[inputs].copy()
    for name, frame in (("stratoq", a), ("baseline", b)):
        service[name + "_pct"] = 100 * frame.served_keys.where(frame.status == "ok") / frame.requested_keys
    service["gap_pp"] = service.stratoq_pct - service.baseline_pct
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    service.to_csv(Path(output_dir) / "flight_pairs.csv")
    paired = service.dropna(subset=["gap_pp"])
    if paired.empty:
        raise ValueError("No matched successful solves.")
    summary = paired.groupby("topology")[["stratoq_pct", "baseline_pct", "gap_pp"]].mean()
    summary["paired"] = paired.groupby("topology").size()
    return summary.round(2)


_EVALUATION_SERIES = (
    ('optimal', 'Certified MILP', '#1f77b4', 's', 'xx'),
    ('relaxed', 'Relaxed SEKRET', '#555555', 'D', 'xx'),
    ('scarq', 'SCAR-Q', 'red', 'o', '////'),
    ('mcrq', 'MCR-Q', 'green', '^', '..'),
    ('stratoq', 'StratoQ', 'purple', '*', '\\\\'),
)
_MIP_INCUMBENT = ('mip_incumbent', 'SEKRET MILP (incl. incumbents)', '#1f77b4', 'D', 'xx')


@mpl.rc_context(_STYLE)
def plot_stratoq_evaluation(runs, *, output_dir=FIGURES, show=True, include_mip_incumbents=False, recovery_rows=None):
    runs = pd.DataFrame(runs)
    if runs.empty:
        return ()
    evaluation_grid = runs[['topology', 'weather', 'mean_kbps']].drop_duplicates()
    recovery = pd.DataFrame(recovery_rows)
    runs = runs.dropna(subset=['served_keys'])
    if 'status' in runs:
        status = runs['status'].fillna('').astype(str).str.lower()
        uncertified = (runs['algorithm'] == 'optimal') & (status != 'optimal')
        if include_mip_incumbents and uncertified.any():
            # Keep all weather dates of the same MILP series together.
            runs = runs.assign(algorithm=runs['algorithm'].mask(runs['algorithm'] == 'optimal', 'mip_incumbent'))
        else:
            runs = runs[~uncertified]
    dates = (
        (('Clear Sky', 'Clear Sky Windy'), 'ClearSkyAvg_Combined'),
        (tuple(value for value in evaluation_grid['weather'].unique() if value not in ('Clear Sky', 'Clear Sky Windy')),
         'WeatherAvg_Combined'),
    )
    files = []
    for weather, suffix in dates:
        scenarios = runs[runs['weather'].isin(weather)]
        if evaluation_grid[evaluation_grid['weather'].isin(weather)].empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
        fig.subplots_adjust(wspace=0)
        for topology, ax in enumerate(axes, start=1):
            case = scenarios[scenarios['topology'] == topology]
            grid = evaluation_grid[(evaluation_grid['topology'] == topology)
                                   & evaluation_grid['weather'].isin(weather)]
            for algorithm, label, color, marker, hatch in (*_EVALUATION_SERIES, _MIP_INCUMBENT):
                keys = case[case['algorithm'] == algorithm]
                if keys.empty:
                    continue
                per_date = keys.groupby(['mean_kbps', 'weather'])['served_keys'].mean()
                stats = per_date.groupby(level='mean_kbps').agg(['mean', 'min', 'max']) * 1e-9
                # Require all expected weather dates for every algorithm.
                expected = grid.groupby('mean_kbps')['weather'].nunique()
                stats = stats.where(per_date.groupby(level='mean_kbps').size().eq(expected), axis=0)
                stats = stats.reindex(expected.index)
                if stats['mean'].isna().all():
                    continue
                x = stats.index.to_numpy()
                ax.plot(x, stats['mean'].to_numpy(), label=label, color=color,
                        linestyle='--' if algorithm == 'mip_incumbent' else '-',
                        marker=marker, markevery=max(1, len(x) // 8), markersize=13)
                ax.fill_between(x, stats['min'].to_numpy(), stats['max'].to_numpy(),
                                facecolor=to_rgba(color, 0.15), hatch=hatch,
                                edgecolor=to_rgba(color, 0.3), rasterized=True)
            # Recovery values are only separate markers at missing averages.
            # A marker is shown only when every expected weather date contributes.
            if not recovery.empty:
                selected = recovery[(recovery['topology'] == topology) & recovery['weather'].isin(weather)]
                expected = grid.groupby('mean_kbps')['weather'].nunique()
                for (algorithm, mean), group in selected.groupby(['algorithm', 'mean_kbps']):
                    if group['weather'].nunique() != expected.get(mean, 0) or group['served_keys'].isna().any():
                        continue
                    results = set(group['result'])
                    if 'interpolated' in results:
                        marker, suffix_label = 'x', 'interpolated estimate'
                    elif 'larger_slot' in results:
                        marker, suffix_label = '+', 'mixed slots'
                    else:
                        continue
                    _, series_label, color, _, _ = next(series for series in _EVALUATION_SERIES if series[0] == algorithm)
                    label = f"{series_label} ({suffix_label})"
                    ax.plot(mean, group['served_keys'].mean() * 1e-9, marker=marker,
                            linestyle='none', color=color, markersize=10, markeredgewidth=2,
                            label=label if label not in ax.get_legend_handles_labels()[1] else '_nolegend_')
            ax.set_xlabel(r'Mean SKR demand $\bar{K}$ (kbps)', fontsize=15)
            ax.tick_params(labelsize=14)
            ax.grid(True, which='both', linestyle='--', alpha=0.5)
            title = f'Topology {topology}'
            x_title, y_title = (0.5, 0.85) if topology < 3 else (0.3, 0.725)
            if topology == 3:
                title += '\n(Dynamic Links)'
            ax.text(x_title, y_title, title, transform=ax.transAxes, fontsize=17, ha='left', va='bottom',
                    bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': 'white', 'alpha': 0.9})
            if topology == 1:
                ax.set_ylabel('Total Served Keys (Gb)', fontsize=15)
            else:
                ax.tick_params(axis='y', left=False, right=False)
        legend_ax = next((ax for ax in axes if ax.lines), None)
        if legend_ax is not None:
            if not recovery.empty and recovery['result'].isin(['interpolated', 'larger_slot']).any():
                handles = {}
                for ax in axes:
                    for handle, label in zip(*ax.get_legend_handles_labels()):
                        handles.setdefault(label, handle)
                legend_ax.legend(handles.values(), handles.keys(), fontsize=13, frameon=True,
                                 borderpad=0.3, labelspacing=0.3, handlelength=1)
            else:
                legend_ax.legend(fontsize=13, frameon=True, borderpad=0.3, labelspacing=0.3, handlelength=1)
        files.append(_save(fig, output_dir, f'online_qkp_k_srv_{suffix}.pdf', show, pad=0.05))
    return tuple(files)
