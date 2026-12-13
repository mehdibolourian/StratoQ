"""HAP–GS geometry, ERA5 weather and parallel secret-key rate calculation."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from runs import tqdm

from data import hap
from config import CONFIG, DEFAULT_WORKERS

_CHANNEL = CONFIG["channel"]
_NETWORK = CONFIG["network"]
_THRESHOLDS = _CHANNEL["era5_thresholds"]
from mobility import EARTH_RADIUS_KM, ERA5_CACHE, ONTARIO_BOUNDS, era5_file, open_era5

# Geometry


def _link_endpoints(edge):
    first_hap = isinstance(edge.n1, hap)
    if first_hap == isinstance(edge.n2, hap):
        raise ValueError("Channel calculation requires one HAP and one GS per link.")
    return (edge.n1, edge.n2, "downlink") if first_hap else (edge.n2, edge.n1, "uplink")


def link_zenith(edge, slots):
    """Return GS zenith angles in degrees using spherical Earth geometry."""
    platform, station, _ = _link_endpoints(edge)
    slots = np.asarray(slots, dtype=int)
    altitude = np.asarray(platform.H)[slots]
    lat = np.radians(np.asarray(platform.la)[slots])
    lon = np.radians(np.asarray(platform.lg)[slots])
    ground_lat, ground_lon = np.radians([station.la, station.lg])
    haversine = np.sin((lat - ground_lat) / 2) ** 2
    haversine += np.cos(lat) * np.cos(ground_lat) * np.sin((lon - ground_lon) / 2) ** 2
    angle = 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    radius = EARTH_RADIUS_KM + altitude
    return np.degrees(np.arctan2(radius * np.sin(angle), radius * np.cos(angle) - EARTH_RADIUS_KM))


def _archived_clear_zenith(platform, station, slots):
    """Use the planar distance formula from the archived clear-sky QKP run."""
    from balloon_qnet import transmittance_simulation as ts

    def projected_xy(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return EARTH_RADIUS_KM * np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon)), axis=-1)

    position = projected_xy(np.asarray(platform.la)[slots], np.asarray(platform.lg)[slots])
    ground = projected_xy(station.la, station.lg)
    altitude = np.asarray(platform.H)[slots]
    horizontal = np.linalg.norm(position - ground, axis=1)
    distance = np.hypot(altitude, horizontal)
    return ts.zenith_angle_from_distance(_NETWORK["ground_altitude_km"], altitude, distance)


def set_link_active_by_zenith(
    links_sup, link_active, syst_T, ZENITH_THRESHOLD=_NETWORK["outage_zenith_deg"],
    p_outage=_NETWORK["outage_probability"], seed=CONFIG["execution"]["seed"],
):
    """Apply the zenith threshold and seeded link failures to the existing topology mask."""
    slots = list(syst_T)
    rng = np.random.default_rng(seed)
    for index, edge in enumerate(links_sup):
        available = (link_zenith(edge, slots) <= ZENITH_THRESHOLD) & (rng.random(len(slots)) >= p_outage)
        link_active[index, slots] *= available
    return link_active


# ERA5 weather


class QKDWeatherModel:
    """Map interpolated hourly precipitation and cloud cover to optical loss inputs."""

    def __init__(self, target_date, bounding_box=ONTARIO_BOUNDS, params_in=None, cache_dir=ERA5_CACHE, *, weather_file=None):
        self.target_date = target_date
        self.params_in = params_in
        file = weather_file or era5_file(target_date, "weather", cache_dir, bounding_box)
        data = open_era5(file, target_date)
        self.hours = data.time.values
        self.lats = data.latitude.values
        self.lons = data.longitude.values
        self.precip = data['tp'].transpose('time', 'latitude', 'longitude').values * 1000.0
        self.snow = data['sf'].transpose('time', 'latitude', 'longitude').values * 1000.0
        self.cloud = data['tcc'].transpose('time', 'latitude', 'longitude').values

    def condition(self, hour, lat, lon):
        iy = np.abs(self.lats - lat).argmin()
        ix = np.abs((self.lons - lon + 180) % 360 - 180).argmin()
        total = np.interp(hour, self.hours, self.precip[:, iy, ix])
        snow = max(0.0, np.interp(hour, self.hours, self.snow[:, iy, ix]))
        rain = max(0.0, total - snow)
        cloud = np.interp(hour, self.hours, self.cloud[:, iy, ix])
        if snow > _THRESHOLDS["heavy_snow_mm_h"]:
            return "heavy_snow", snow
        if rain > _THRESHOLDS["heavy_rain_mm_h"]:
            return "heavy_rain", rain
        if snow > _THRESHOLDS["light_snow_mm_h"]:
            return "light_snow", snow
        if rain > _THRESHOLDS["light_rain_mm_h"]:
            return "light_rain", rain
        if cloud > _THRESHOLDS["dense_cloud_fraction"]:
            return "dense_cloud", _CHANNEL["weather"]["dense_cloud"]["visibility_km"]
        if cloud > _THRESHOLDS["thin_cloud_fraction"]:
            return "thin_cloud", _CHANNEL["weather"]["thin_cloud"]["visibility_km"]
        return "clear", 0.0


# Secret-key rates


def _key_rate(point, params, correction):
    from balloon_qnet import transmittance_simulation as ts

    direction, zenith, altitude, weather, value = point
    kwargs = {}
    if weather.endswith(("rain", "snow")):
        kwargs["rate_mm_h"] = value
    elif weather.endswith("cloud"):
        kwargs["visibility_km"] = value
    eta = ts.channel_theory_zenith(
        direction, _NETWORK["ground_altitude_km"], altitude, zenith, correction, params, weather=weather, **kwargs,
    )
    return float(ts.skr_from_eta(eta, bound=_CHANNEL["bound"]))


def _channel_points(links, slots, theta, weather_model, archived_clear_geometry):
    points = []
    for edge in links:
        platform, station, direction = _link_endpoints(edge)
        zenith = (_archived_clear_zenith(platform, station, slots)
                  if archived_clear_geometry else link_zenith(edge, slots))
        altitude = np.asarray(platform.H)[slots]
        for t, angle, height in zip(slots, zenith, altitude):
            weather, value = (
                weather_model.condition(t * theta / 3600, station.la, station.lg)
                if weather_model is not None else ("clear", 0.0)
            )
            points.append((direction, float(angle), float(height), weather, float(value)))
    return points


def _store_rates(file, key, rates):
    file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=file.parent, suffix=".npz", delete=False) as temp:
        partial_path = Path(temp.name)
        try:
            np.savez_compressed(temp, key=key, rates=rates)
            temp.close()
            partial_path.replace(file)
        finally:
            partial_path.unlink(missing_ok=True)


def populate_key_rates(
    links, syst, *, wind_speed=_CHANNEL["optical"]["u_rms"], weather_model=None, result_file=None,
    params_in=None, correction=None, archived_clear_geometry=False,
    max_workers=DEFAULT_WORKERS, progress=True, progress_label=None,
):
    """Fill link capacities in bits/s with the theoretical Devetak–Winter bound."""
    from balloon_qnet import transmittance_simulation as ts

    slots = list(syst.T)
    if not links:
        return []
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be positive.")
    params = dict(ts.params)
    if wind_speed == _CHANNEL["windy"]["u_rms"]:
        params.update(_CHANNEL["windy"])
    params["u_rms"] = wind_speed
    if weather_model is not None and weather_model.params_in is not None:
        params.update(weather_model.params_in)
    if params_in is not None:
        params.update(params_in)
    if correction is None:
        correction = _CHANNEL["clear_corrections" if weather_model is None else "weather_corrections"]
    archived_clear_geometry = archived_clear_geometry and weather_model is None
    points = _channel_points(links, slots, syst.THETA, weather_model, archived_clear_geometry)
    shape = (len(links), len(slots))
    file = Path(result_file) if result_file is not None else None
    cache_version = 2 if archived_clear_geometry else 1
    inputs = (cache_version, shape, sorted(params.items()), _CHANNEL,
              _NETWORK["ground_altitude_km"], correction, points)
    key = hashlib.sha256(repr(inputs).encode()).hexdigest()
    rates = None
    if file is not None and file.is_file():
        try:
            with np.load(file, allow_pickle=False) as cached:
                if cached["key"].item() == key and cached["rates"].shape == shape:
                    rates = cached["rates"]
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass

    if rates is None:
        from balloon_qnet.balloon_qnet.lowtran_piccia import ensure_lowtran

        unique = list(dict.fromkeys(point for point in points if archived_clear_geometry or point[1] <= _CHANNEL["max_zenith_deg"]))
        if unique:
            ensure_lowtran()
        available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        workers = max_workers or min(16, available_cpus)
        workers = min(workers, len(unique))
        worker = partial(_key_rate, params=params, correction=correction)
        label = progress_label or (f"SKR {weather_model.target_date}" if weather_model is not None else "SKR clear sky")
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                stream = pool.map(worker, unique, chunksize=max(1, len(unique) // (8 * workers)))
                values = list(tqdm(stream, total=len(unique), desc=label, unit="point", disable=not progress))
        else:
            values = [worker(point) for point in tqdm(unique, desc=label, unit="point", disable=not progress)]
        computed = dict(zip(unique, values))
        rates = np.asarray([computed.get(point, 0.0) for point in points]).reshape(shape)
        if file is not None:
            _store_rates(file, key, rates)
    result = rates.tolist()
    for edge, row in zip(links, result):
        edge.K_MAX = row
    return result
