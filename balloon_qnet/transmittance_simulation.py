"""Weather-aware quantum channel efficiency and SKR bounds."""

import math

import numpy as np

if __package__:
    from .balloon_qnet import transmittance
    from .balloon_qnet.free_space_losses import DownlinkChannel, UplinkChannel
else:
    from balloon_qnet import transmittance
    from balloon_qnet.free_space_losses import DownlinkChannel, UplinkChannel

from config import CONFIG

RE = CONFIG["network"]["earth_radius_km"]
_CHANNEL = CONFIG["channel"]
_ATTENUATION = _CHANNEL["attenuation"]
params = _CHANNEL["optical"].copy()
ratesources = _CHANNEL["source_rate_hz"]
sourceeff = _CHANNEL["source_efficiency"]
QBER = _CHANNEL["qber"]
simtime = _CHANNEL.get("simulation_time", 50000) #_CHANNEL["simulation_time"]
DEFAULT_WEATHER_SCENARIOS = _CHANNEL["weather"]


# Geometry helpers

def slant_range(gs_alt, platform_alt, zenith_angle_deg):
    """
    Compute GS-platform slant range using spherical Earth geometry.

    Parameters
    ----------
    gs_alt : float
        Ground station altitude [km].

    platform_alt : float
        Platform altitude [km]. For example, 25 km for HAP or 500 km for LEO.

    zenith_angle_deg : float
        Zenith angle at the GS [degrees].

    Returns
    -------
    float
        Slant range [km].
    """
    theta = np.radians(zenith_angle_deg)

    RG = RE + gs_alt
    RP = RE + platform_alt

    inside = RP**2 - RG**2 * (np.sin(theta) ** 2)
    inside = max(inside, 0.0)

    return np.sqrt(inside) - RG * np.cos(theta)


def zenith_angle_from_distance(gs_alt, platform_alt, distance):
    """
    Compute zenith angle from GS-platform LoS distance.
    """
    RG = RE + gs_alt
    RP = RE + platform_alt
    L = distance

    cos_theta = -(RG**2 + L**2 - RP**2) / (2.0 * RG * L)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    return np.degrees(np.arccos(cos_theta))


# Weather attenuation

def resolve_weather_scenario(
    weather="clear",
    visibility_km=None,
    rate_mm_h=None,
    layer_height_km=None,
):
    """
    Resolve weather condition from a string or custom dictionary,
    supporting both visibility (fog/cloud) and rate (rain/snow) parameters.
    """
    if isinstance(weather, dict):
        scenario = dict(weather)
    else:
        weather = weather.lower()

        if weather not in DEFAULT_WEATHER_SCENARIOS:
            raise ValueError(
                f"Unknown weather='{weather}'. Available options: "
                f"{list(DEFAULT_WEATHER_SCENARIOS.keys())}"
            )

        scenario = dict(DEFAULT_WEATHER_SCENARIOS[weather])

    if visibility_km is not None:
        scenario["visibility_km"] = visibility_km
        
    if rate_mm_h is not None:
        scenario["rate_mm_h"] = rate_mm_h

    if layer_height_km is not None:
        scenario["layer_height_km"] = layer_height_km

    return scenario


def fog_haze_cloud_q_chu(visibility_km):
    """
    Visibility exponent for fog/cloud attenuation.

    q = 1.6,              V > 50 km
    q = 1.3,              6 km < V <= 50 km
    q = 0.585 V^(1/3),    V <= 6 km
    """
    V = visibility_km

    if V > 50.0:
        return 1.6
    elif V > 6.0:
        return 1.3
    else:
        return 0.585 * (V ** (1.0 / 3.0))


def weather_specific_attenuation_db_per_km(
    weather="clear",
    visibility_km=None,
    rate_mm_h=None,
    wavelength_nm=params["wavelength"] * 1e9,
    snow_type=_ATTENUATION["snow_type"]
):
    """
    Compute weather-specific attenuation coefficient gamma_w [dB/km].

    Models:
      clear:
          gamma = 0

      fog / haze / cloud (Mie scattering):
          gamma = (16.98 / V) * (lambda / 550)^(-q)

      rain (Carbonneau model):
          gamma = 1.076 * R^0.67

      snow (Kaushal et al. model):
          gamma = p * S^q
    """
    scenario = resolve_weather_scenario(
        weather=weather,
        visibility_km=visibility_km,
        rate_mm_h=rate_mm_h,
        layer_height_km=None,
    )

    kind = scenario["kind"]

    if kind == "clear":
        return 0.0

    if kind == "fog_haze_cloud":
        V = scenario.get("visibility_km")
        if V is None or V <= 0.0 or not np.isfinite(V):
            raise ValueError("visibility_km must be positive and finite for fog/cloud.")
        q = fog_haze_cloud_q_chu(V)
        return (_ATTENUATION["fog_cloud_coefficient"] / V) * (wavelength_nm / _ATTENUATION["fog_cloud_reference_nm"]) ** (-q)

    if kind == "rain":
        R = scenario.get("rate_mm_h")
        if R is None or R < 0.0:
            raise ValueError("rate_mm_h must be positive for rain.")
        return _ATTENUATION["rain_coefficient"] * R ** _ATTENUATION["rain_exponent"]

    if kind == "snow":
        S = scenario.get("rate_mm_h")
        if S is None or S < 0.0:
            raise ValueError("rate_mm_h must be positive for snow.")
        
        if snow_type not in ("dry", "wet"):
            raise ValueError(f"Unknown snow type: {snow_type}")
        slope, intercept, exponent = (
            _ATTENUATION[f"{snow_type}_snow_{name}"] for name in ("slope", "intercept", "exponent")
        )
        return (slope * wavelength_nm + intercept) * S ** exponent

    raise ValueError(f"Unsupported weather kind='{kind}'.")


def weather_path_length_km(
    gs_alt,
    platform_alt,
    zenith_angle_deg,
    weather="clear",
    layer_height_km=None,
):
    """
    Compute optical path length inside the weather layer.

    R_w = H_w / cos(zenith)
    """
    scenario = resolve_weather_scenario(
        weather=weather,
        visibility_km=None,
        layer_height_km=layer_height_km,
    )

    if scenario["kind"] == "clear":
        return 0.0

    H_w = scenario["layer_height_km"]

    if H_w <= 0.0:
        return 0.0

    vertical_separation = max(0.0, platform_alt - gs_alt)

    if vertical_separation <= 0.0:
        return 0.0

    effective_weather_height = min(H_w, vertical_separation)

    cos_z = np.cos(np.radians(zenith_angle_deg))
    cos_z = max(cos_z, 1e-6)

    R_w = effective_weather_height / cos_z
    total_los = slant_range(gs_alt, platform_alt, zenith_angle_deg)

    return min(R_w, total_los)


def weather_transmission(
    gs_alt,
    platform_alt,
    zenith_angle_deg,
    weather="clear",
    visibility_km=None,
    rate_mm_h=None,
    layer_height_km=None,
    wavelength_nm=params["wavelength"] * 1e9,
):
    """
    Compute weather transmission factor using rate-based or visibility-based attenuation.
    """
    gamma_w = weather_specific_attenuation_db_per_km(
        weather=weather,
        visibility_km=visibility_km,
        rate_mm_h=rate_mm_h,
        wavelength_nm=wavelength_nm,
    )

    R_w = weather_path_length_km(
        gs_alt=gs_alt,
        platform_alt=platform_alt,
        zenith_angle_deg=zenith_angle_deg,
        weather=weather,
        layer_height_km=layer_height_km,
    )

    T_weather = 10.0 ** (-(gamma_w * R_w) / 10.0)

    return float(np.clip(T_weather, 0.0, 1.0)), gamma_w, R_w


def total_atmospheric_transmittance(
    gs_alt,
    platform_alt,
    zenith_angle_deg,
    params_in,
    weather="clear",
    visibility_km=None,
    rate_mm_h=None,
    layer_height_km=None,
    return_details=False,
):
    """
    Combine LOWTRAN and weather transmission.
    """
    wavelength_nm = params_in["wavelength"] * 1e9

    T_lowtran = transmittance.slant(
        gs_alt,
        platform_alt,
        wavelength_nm,
        zenith_angle_deg,
        ihaze=params_in.get("ihaze", 5),
    )

    T_weather, gamma_w, R_w = weather_transmission(
        gs_alt=gs_alt,
        platform_alt=platform_alt,
        zenith_angle_deg=zenith_angle_deg,
        weather=weather,
        visibility_km=visibility_km,
        rate_mm_h=rate_mm_h,
        layer_height_km=layer_height_km,
        wavelength_nm=wavelength_nm,
    )

    T_total = float(np.clip(T_lowtran * T_weather, 0.0, 1.0))

    if return_details:
        return T_total, {
            "T_lowtran": T_lowtran,
            "T_weather": T_weather,
            "gamma_weather_db_per_km": gamma_w,
            "weather_path_km": R_w,
            "Tatm_total": T_total,
        }

    return T_total


# Channel models

def make_channel(
    direction,
    gs_alt,
    platform_alt,
    zenith,
    n_correction,
    params_in,
    Tatm,
):
    """
    Construct uplink or downlink free-space channel.
    """
    if direction == "uplink":
        return UplinkChannel(
            params_in["W0"],
            params_in["rx_aperture_up"],
            params_in["obs_ratio"],
            n_correction,
            params_in["Cn0"],
            params_in["u_rms"],
            params_in["wavelength"],
            gs_alt,
            platform_alt,
            zenith,
            pointing_error=params_in["pointing_error"],
            tracking_efficiency=params_in["tracking_efficiency"],
            Tatm=Tatm,
        )

    if direction == "downlink":
        return DownlinkChannel(
            params_in["W0"],
            params_in["rx_aperture_down"],
            params_in["obs_ratio"],
            n_correction,
            params_in["Cn0"],
            params_in["u_rms"],
            params_in["wavelength"],
            gs_alt,
            platform_alt,
            zenith,
            pointing_error=params_in["pointing_error"],
            tracking_efficiency=params_in["tracking_efficiency"],
            Tatm=Tatm,
        )

    raise ValueError("direction must be 'uplink' or 'downlink'.")


def channel_theory_zenith(
    direction,
    gs_alt,
    platform_alt,
    zenith_angle_deg,
    n_correction,
    params_in,
    weather="clear",
    visibility_km=None,
    rate_mm_h=None,
    layer_height_km=None,
    return_details=False,
):
    """
    Compute theoretical mean channel efficiency at a GS zenith angle.
    """
    distance = slant_range(
        gs_alt=gs_alt,
        platform_alt=platform_alt,
        zenith_angle_deg=zenith_angle_deg,
    )

    Tatm, details = total_atmospheric_transmittance(
        gs_alt=gs_alt,
        platform_alt=platform_alt,
        zenith_angle_deg=zenith_angle_deg,
        params_in=params_in,
        weather=weather,
        visibility_km=visibility_km,
        rate_mm_h=rate_mm_h,
        layer_height_km=layer_height_km,
        return_details=True,
    )

    channel = make_channel(
        direction=direction,
        gs_alt=gs_alt,
        platform_alt=platform_alt,
        zenith=zenith_angle_deg,
        n_correction=n_correction,
        params_in=params_in,
        Tatm=Tatm,
    )

    eta = np.arange(1e-7, 1.0, 1e-3)

    mean_eta = channel._compute_mean_channel_efficiency(
        eta,
        distance,
        detector_efficiency=params_in["detector_eff"],
    )

    if return_details:
        details["zenith_deg"] = zenith_angle_deg
        details["distance_km"] = distance
        details["platform_alt_km"] = platform_alt
        details["weather"] = weather
        return mean_eta, details

    return mean_eta


def channel_theory(
    direction,
    gs_alt,
    hap_alt,
    distance,
    n_correction,
    params_in,
    weather="clear",
    visibility_km=None,
    rate_mm_h=None,
    layer_height_km=None,
    return_details=False,
):
    """
    Compute theoretical mean channel efficiency from LoS distance.
    """
    zenith = zenith_angle_from_distance(gs_alt, hap_alt, distance)

    return channel_theory_zenith(
        direction=direction,
        gs_alt=gs_alt,
        platform_alt=hap_alt,
        zenith_angle_deg=zenith,
        n_correction=n_correction,
        params_in=params_in,
        weather=weather,
        visibility_km=visibility_km,
        rate_mm_h=rate_mm_h,
        layer_height_km=layer_height_km,
        return_details=return_details,
    )


def channel_simulation(
    direction,
    gs_alt,
    hap_alt,
    distance,
    n_correction,
    weather="clear",
    visibility_km=None,
    layer_height_km=None,
    params_in=None,
    return_details=False,
):
    """
    Simulate BB84 over a weather-aware HAP-GS free-space channel.
    """
    try:
        import netsquid as ns
    except ModuleNotFoundError as error:
        raise RuntimeError("The BB84 discrete-event simulation requires NetSquid.") from error

    if __package__:
        from .balloon_qnet import QEuropeFunctions as protocol
        from .balloon_qnet.free_space_losses import CachedChannel
    else:
        from balloon_qnet import QEuropeFunctions as protocol
        from balloon_qnet.free_space_losses import CachedChannel

    if params_in is None:
        params_in = params

    ns.sim_reset()

    zenith = zenith_angle_from_distance(gs_alt, hap_alt, distance)

    Tatm, details = total_atmospheric_transmittance(
        gs_alt=gs_alt,
        platform_alt=hap_alt,
        zenith_angle_deg=zenith,
        params_in=params_in,
        weather=weather,
        visibility_km=visibility_km,
        layer_height_km=layer_height_km,
        return_details=True,
    )

    net = protocol.QEurope("HAPNet")
    gs_name, hap_name = "QonnectorGS", "QonnectorHAP"
    net.Add_Qonnector(gs_name)
    net.Add_Qonnector(hap_name)

    channel = make_channel(
        direction=direction,
        gs_alt=gs_alt,
        platform_alt=hap_alt,
        zenith=zenith,
        n_correction=n_correction,
        params_in=params_in,
        Tatm=Tatm,
    )

    loss_samples = channel._compute_loss_probability(
        distance,
        math.ceil(simtime / params_in["init_time"]),
    )

    loss_model = CachedChannel(loss_samples)

    net.connect_qonnectors(
        gs_name,
        hap_name,
        distance=distance,
        loss_model=loss_model,
    )

    gs = net.network.get_node(gs_name)
    hap = net.network.get_node(hap_name)

    sender, receiver = (gs, hap) if direction == "uplink" else (hap, gs)
    send = protocol.SendBB84(
        receiver, protocol.Qonnector_init_succ, protocol.Qonnector_init_flip, sender
    )
    recv = protocol.ReceiveProtocol(
        sender, params_in["detector_eff"], protocol.Qonnector_meas_flip, True, receiver
    )

    send.start()
    recv.start()

    ns.sim_run(simtime)

    sent = sender.QlientKeys[receiver.name]
    received = receiver.QlientKeys[sender.name]
    efficiency = len(received) / max(1, len(sent))

    if return_details:
        sifted = protocol.Sifting(sent, received)
        details["zenith_deg"] = zenith
        details["distance_km"] = distance
        details["weather"] = weather
        details["sifted_key_length"] = len(sifted)
        return efficiency, details

    return efficiency


# Secret-key rate helpers

def h(p):
    """
    Binary entropy.
    """
    if p <= 0.0 or p >= 1.0:
        return 0.0

    return -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)


def compute_skr(efficiency):
    """
    Devetak-Winter-style BB84 SKR.
    """
    if efficiency <= 0.0:
        return 0.0

    raw_rate = ratesources * sourceeff * efficiency

    return raw_rate * (1.0 - 2.0 * h(QBER))


def clip_eta(eta, eps=1e-300):
    """
    Clip efficiency to avoid invalid values on log-scale plots.
    """
    return float(np.clip(eta, eps, 1.0 - 1e-15))


def plob_skr_bps(eta):
    """
    PLOB upper bound in bps.
    """
    eta = clip_eta(eta)

    return -ratesources * sourceeff * np.log1p(-eta) / math.log(2.0)


def skr_from_eta(eta, bound="DW"):
    """
    Convert channel efficiency to SKR according to DW or PLOB.
    """
    bound = bound.upper()
    if bound == "DW":
        return compute_skr(eta)

    if bound == "PLOB":
        return plob_skr_bps(eta)

    raise ValueError("bound must be either 'DW' or 'PLOB'.")


def geometric_eta(distance_km, params_in, direction="downlink"):
    """
    Geometric-loss-only channel efficiency.

        eta_geo = D_rx^2 / (D_tx + 1.22 lambda L / D_tx)^2

    This includes detector efficiency for consistency with the SKR functions.
    """
    L_m = distance_km * 1e3
    wavelength = params_in["wavelength"]
    D_tx = 2.0 * params_in["W0"]

    if direction == "downlink":
        D_rx = params_in["rx_aperture_down"]
    elif direction == "uplink":
        D_rx = params_in["rx_aperture_up"]
    else:
        raise ValueError("direction must be 'uplink' or 'downlink'.")

    eta = D_rx**2 * (D_tx + (1.22 * wavelength / D_tx) * L_m) ** (-2)

    return clip_eta(eta * params_in["detector_eff"])


# Optimistic same-optics platform references

def platform_clear_sky_reference_skr_zenith(
    platform_altitude_km,
    zenith_angle_deg,
    gs_altitude_km=0.0,
    params_in=None,
    direction="downlink",
    bound="DW",
    use_lowtran=True,
    fallback_to_vacuum_if_lowtran_fails=True,
    return_details=False,
):
    """
    Optimistic clear-sky same-optics platform reference.

    Intended use:
      - HAP geometric/LOWTRAN reference
      - LEO 500 km optimistic same-optics reference

    Assumptions:
      - clear sky
      - geometric loss
      - optional LOWTRAN transmittance
      - no weather
      - no satellite pass dynamics
      - no satellite-specific pointing/acquisition/tracking penalties

    For LEO, this is a reference curve, not a full satellite-QKD simulator.
    """
    if params_in is None:
        params_in = params

    distance_km = slant_range(
        gs_alt=gs_altitude_km,
        platform_alt=platform_altitude_km,
        zenith_angle_deg=zenith_angle_deg,
    )

    eta_geo = geometric_eta(
        distance_km=distance_km,
        params_in=params_in,
        direction=direction,
    )

    T_lowtran = 1.0

    if use_lowtran:
        wavelength_nm = params_in["wavelength"] * 1e9

        try:
            T_lowtran = transmittance.slant(
                gs_altitude_km,
                platform_altitude_km,
                wavelength_nm,
                zenith_angle_deg,
                ihaze=params_in.get("ihaze", 5),
            )
        except Exception:
            if fallback_to_vacuum_if_lowtran_fails:
                T_lowtran = 1.0
            else:
                raise

    eta_total = clip_eta(eta_geo * T_lowtran)
    skr = skr_from_eta(eta_total, bound=bound)

    if return_details:
        return skr, {
            "distance_km": distance_km,
            "zenith_deg": zenith_angle_deg,
            "platform_alt_km": platform_altitude_km,
            "eta_geo": eta_geo,
            "T_lowtran": T_lowtran,
            "eta_total": eta_total,
        }

    return skr

