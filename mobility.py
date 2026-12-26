"""Measured flight traces and ERA5-driven HAP station-keeping."""

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from config import CONFIG, RESULTS_DIR

_MOBILITY = CONFIG["mobility"]
EARTH_RADIUS_KM = CONFIG["network"]["earth_radius_km"]
DATA_DIR = Path(__file__).resolve().parent / _MOBILITY["dataset_dir"]
ERA5_CACHE = RESULTS_DIR / "cache" / "era5"
ONTARIO_BOUNDS = _MOBILITY["wind_bounds"]
PRESSURE_ALTITUDE_KM = {int(key): value for key, value in _MOBILITY["pressure_altitude_km"].items()}
INTEGRATION_SECONDS = _MOBILITY["integration_seconds"]
CLIMB_KM_PER_SECOND = _MOBILITY["climb_m_per_second"] / 1000
TRAINING_DATES = tuple(_MOBILITY["training_dates"])
_ORIGIN = _MOBILITY["station_keeping_origin"]


def latlon_to_tangent(lon, lat, lon0, lat0):
    east = EARTH_RADIUS_KM * np.radians(lon - lon0) * np.cos(np.radians(lat0))
    north = EARTH_RADIUS_KM * np.radians(lat - lat0)
    return east, north


def tangent_to_latlon(x, y, lon0, lat0):
    lon = lon0 + np.degrees(x / (EARTH_RADIUS_KM * np.cos(np.radians(lat0))))
    lat = lat0 + np.degrees(y / EARTH_RADIUS_KM)
    return lon, lat


def _sphere_vectors(lats, lons):
    lat, lon = np.radians(lats), np.radians(lons)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def shift_trajectory(lats, lons, new_lat0, new_lon0):
    """Rotate a trajectory to a new start while preserving its spherical distances."""
    from scipy.spatial.transform import Rotation

    vectors = _sphere_vectors(lats, lons)
    start = vectors[0]
    target = _sphere_vectors(new_lat0, new_lon0)
    axis = np.cross(start, target)
    sine = np.linalg.norm(axis)
    cosine = np.dot(start, target)
    if sine > 1e-12:
        rotated = Rotation.from_rotvec(axis * (np.arctan2(sine, cosine) / sine)).apply(vectors)
    elif cosine < 0:
        basis = np.eye(3)[np.argmin(np.abs(start))]
        axis = np.cross(start, basis)
        rotated = Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).apply(vectors)
    else:
        rotated = vectors
    new_lat = np.degrees(np.arctan2(rotated[:, 2], np.hypot(rotated[:, 0], rotated[:, 1])))
    longitude = np.degrees(np.arctan2(rotated[:, 1], rotated[:, 0]))
    longitude = new_lon0 + (longitude - new_lon0 + 180) % 360 - 180
    new_lat[0], longitude[0] = new_lat0, new_lon0
    return new_lat, longitude


@lru_cache(maxsize=4)
def _flight_data(file, *, sort_first=False):
    columns = ["Time_s", "Longitude_deg", "Latitude_deg", "Altitude_m"]
    trace = pd.read_csv(file, usecols=columns)
    if sort_first:
        return trace.sort_values("Time_s").drop_duplicates("Time_s")
    return trace.drop_duplicates("Time_s").sort_values("Time_s")


def load_flight_trajectory(seconds, file=DATA_DIR / _MOBILITY["flight_trace"]):
    """Return longitude, latitude and altitude in km at the requested elapsed seconds."""
    trace = _flight_data(Path(file).resolve())
    seconds = np.asarray(seconds)
    times = trace["Time_s"].to_numpy()
    if np.any(seconds < times[0]) or np.any(seconds > times[-1]):
        raise ValueError(f"Flight trace covers {times[0]:g} to {times[-1]:g} seconds.")
    longitude = np.degrees(np.interp(seconds, times, np.unwrap(np.radians(trace["Longitude_deg"]))))
    latitude = np.interp(seconds, times, trace["Latitude_deg"])
    altitude = np.interp(seconds, times, trace["Altitude_m"]) / 1000.0
    return longitude, latitude, altitude


def _pointing_angles_deg(reference, sightlines):
    turn = np.linalg.norm(np.cross(reference, sightlines), axis=1)
    alignment = np.einsum("ij,ij->i", reference, sightlines)
    return np.degrees(np.arctan2(turn, alignment))


def _angular_slot_drift(times, sightlines, slot_seconds):
    full_slots = int(times[-1] // slot_seconds)
    if not full_slots:
        return np.nan, np.nan

    boundaries = np.arange(full_slots + 1) * slot_seconds
    boundary_sightlines = np.column_stack([
        np.interp(boundaries, times, coordinate) for coordinate in sightlines.T
    ])
    reference = boundary_sightlines[:-1]
    maxima = _pointing_angles_deg(reference, boundary_sightlines[1:])

    # The interpolated end of each complete slot is already included above.
    stop = np.searchsorted(times, boundaries[-1], side="left")
    slot = np.searchsorted(boundaries, times[:stop], side="right") - 1
    angles = _pointing_angles_deg(reference[slot], sightlines[:stop])
    np.maximum.at(maxima, slot, angles)
    return maxima.max(), maxima.mean()


def slot_granularity_drift(slot_lengths, file=DATA_DIR / _MOBILITY["flight_trace"], *, on_result=None):
    """Return archived relative drift and pointing drift for Figure 8."""
    trace = _flight_data(Path(file).resolve(), sort_first=True)
    times = trace["Time_s"].to_numpy()
    if len(times) < 2:
        raise ValueError("Slot granularity requires at least two distinct flight timestamps.")
    times = times - times[0]
    directions = _sphere_vectors(trace["Latitude_deg"], trace["Longitude_deg"])
    radius_m = EARTH_RADIUS_KM * 1000
    positions = directions * (radius_m + trace["Altitude_m"].to_numpy())[:, None]
    ground = radius_m * directions[0]
    sightlines = positions - ground

    relative = np.full((len(slot_lengths), 2), np.nan)
    angular = np.full_like(relative, np.nan)
    for i, slot in enumerate(slot_lengths):
        sampled = positions[::slot]
        if len(sampled) >= 2:
            displacement = np.linalg.norm(np.diff(sampled, axis=0), axis=1)
            slant_range = np.linalg.norm(sampled[:-1] - ground, axis=1)
            ratio = displacement / slant_range
            relative[i] = np.max(ratio * 100), np.mean(ratio * 100)
        angular[i] = _angular_slot_drift(times, sightlines, slot)
        if on_result is not None:
            on_result(slot, relative[i], angular[i])
    return relative, angular


def apply_trajectory(hnodes, lons, lats, alts):
    """Reuse the same trajectory and altitude profile at each HAP's start."""
    for node in hnodes:
        lat, lon = shift_trajectory(lats, lons, node.la[0], node.lg[0])
        node.la = lat.tolist()
        node.lg = lon.tolist()
        node.H = np.asarray(alts).tolist()


def update_coordinates(method, hnodes, syst):
    seconds = np.asarray(syst.T) * syst.THETA
    if method != "stratotegic":
        raise ValueError("Use 'stratotegic' for the measured flight trajectory.")
    apply_trajectory(hnodes, *load_flight_trajectory(seconds))


def era5_file(target_date, kind, cache_dir=ERA5_CACHE, bounding_box=ONTARIO_BOUNDS):
    """Find a date-specific ERA5 NetCDF or retrieve it with configured CDS credentials."""
    target = date.fromisoformat(target_date)
    dest = Path(cache_dir) / f"era5_{kind}_{target}.nc"
    if dest.is_file():
        return dest
    override = ERA5_CACHE / dest.name
    if override.is_file():
        return override
    bundled = DATA_DIR / "era5" / dest.name
    if bundled.is_file():
        return bundled

    try:
        import cdsapi
        client = cdsapi.Client()
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError(
            f"ERA5 {kind} data for {target} is missing at {dest}. "
            "Supply the NetCDF there or install cdsapi and configure Copernicus CDS credentials."
        ) from exc

    request = {
        "product_type": ["reanalysis"],
        "year": [f"{target.year:04d}"],
        "month": [f"{target.month:02d}"],
        "day": [f"{target.day:02d}"],
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": list(bounding_box),
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    if kind == "wind":
        product = "reanalysis-era5-pressure-levels"
        request["variable"] = ["u_component_of_wind", "v_component_of_wind"]
        request["pressure_level"] = [str(level) for level in PRESSURE_ALTITUDE_KM]
    elif kind == "weather":
        product = "reanalysis-era5-single-levels"
        request["variable"] = ["total_precipitation", "total_cloud_cover", "snowfall"]
    else:
        raise ValueError(f"Unknown ERA5 product: {kind}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        import xarray as xr

        first, last, partial = (Path(tmp) / name for name in ("day.nc", "next.nc", dest.name))
        print(f"Downloading ERA5 {kind} for {target}", flush=True)
        client.retrieve(product, request, str(first))
        tomorrow = target + timedelta(days=1)
        request.update(year=[f"{tomorrow.year:04d}"], month=[f"{tomorrow.month:02d}"],
                       day=[f"{tomorrow.day:02d}"], time=["00:00"])
        client.retrieve(product, request, str(last))
        with xr.open_dataset(first) as day, xr.open_dataset(last) as midnight:
            time_dim = "valid_time" if "valid_time" in day.dims else "time"
            xr.concat((day, midnight), dim=time_dim).to_netcdf(partial)
        partial.replace(dest)
    return dest


def open_era5(file, target_date):
    """Load the selected UTC day, with elapsed hours as a numeric coordinate."""
    import xarray as xr

    with xr.open_dataset(file) as source:
        rename = {
            name: target
            for name, target in (("valid_time", "time"), ("pressure_level", "level"))
            if name in source.dims
        }
        source = source.rename(rename)
        if "time" not in source.coords:
            raise ValueError(f"Missing ERA5 time coordinate in {file}.")
        midnight = np.datetime64(target_date, "h")
        hours = (source.time.values - midnight) / np.timedelta64(1, "h")
        indices = np.flatnonzero((hours >= 0) & (hours <= 24))
        if len(indices) < 2 or 0 not in hours[indices] or np.max(hours[indices]) < 23:
            raise ValueError(f"{file} does not contain a complete UTC day for {target_date}.")
        source = source.isel(time=indices).assign_coords(time=hours[indices]).sortby("time")
        for coord in ("latitude", "longitude"):
            source = source.sortby(coord)
        return source.load()


def _wind_field(file, target_date):
    levels = list(PRESSURE_ALTITUDE_KM)
    altitudes = np.asarray(list(PRESSURE_ALTITUDE_KM.values()))
    ds = open_era5(file, target_date).sel(level=levels)
    axes = (ds.time.values, altitudes, ds.latitude.values, ds.longitude.values)
    dims = ("time", "level", "latitude", "longitude")
    vectors = np.stack((ds.u.transpose(*dims).values, ds.v.transpose(*dims).values), axis=-1)
    field = RegularGridInterpolator(axes, vectors, bounds_error=False, fill_value=None)

    def wind(hour, alt, lat, lon):
        lon = axes[3][0] + (lon - axes[3][0] + 180) % 360 - 180
        points = np.column_stack(np.broadcast_arrays(hour, alt, lat, lon))
        return field(np.clip(points, [axis[0] for axis in axes], [axis[-1] for axis in axes]))

    return wind


def station_keeping_trajectory(
    target_date, syst, *, longitude=_ORIGIN[0], latitude=_ORIGIN[1], cache_dir=ERA5_CACHE,
    wind_file=None, initial_altitude=_ORIGIN[2], progress=False,
):
    """Follow the ERA5 wind while choosing each reachable altitude to limit drift."""
    if wind_file is None:
        wind_file = era5_file(target_date, "wind", cache_dir)
    wind = _wind_field(wind_file, target_date)
    times = np.asarray(syst.T) * syst.THETA
    if not len(times) or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Station-keeping slots must start at zero and increase.")

    altitudes = np.asarray(list(PRESSURE_ALTITUDE_KM.values()))
    lon, lat, height = longitude, latitude, initial_altitude
    trace = [(lon, lat, height)]
    intervals = zip(times[:-1], times[1:])
    if progress:
        from runs import tqdm

        intervals = tqdm(intervals, total=len(times) - 1, desc=f"Station-keeping {target_date}", unit="slot")
    for start, stop in intervals:
        for elapsed in range(int(start), int(stop), INTEGRATION_SECONDS):
            dt = min(INTEGRATION_SECONDS, stop - elapsed)
            climb = CLIMB_KM_PER_SECOND * dt
            reachable = height + np.clip(altitudes - height, -climb, climb)
            velocities = wind(elapsed / 3600.0, reachable, lat, lon)
            predicted_lon = lon + velocities[:, 0] * dt / (111_000 * np.cos(np.radians(lat)))
            predicted_lat = lat + velocities[:, 1] * dt / 111_000
            east = (predicted_lon - longitude) * np.cos(np.radians((predicted_lat + latitude) / 2))
            north = predicted_lat - latitude
            chosen = np.argmin(east**2 + north**2)
            lon, lat, height = predicted_lon[chosen], predicted_lat[chosen], reachable[chosen]
        trace.append((lon, lat, height))

    return tuple(np.asarray(trace).T)
