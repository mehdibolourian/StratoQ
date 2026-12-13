"""Daily secret-key rate demand profiles."""

from itertools import combinations

import numpy as np

from data import demand
from config import CONFIG

_DEMAND = CONFIG["demand"]


def generate_demands(
    gnodes, syst, mean_kbps=CONFIG["evaluation_sweep"]["start"],
    amp=_DEMAND["amplitude"], noise_std=_DEMAND["noise_std"],
    pair_subset=None, distance_scaling=True, *, seed=None, multiplicative_noise=False,
):
    """Return GS-pair demand profiles in bits/s from nominal demand in kb/s."""
    day = CONFIG["network"]["horizon_seconds"]
    elapsed = (np.asarray(syst.T) * syst.THETA) % day
    profile = 1.0 + amp * np.sin(np.pi * elapsed / day) ** 4

    pairs = combinations(range(len(gnodes)), 2) if pair_subset is None else pair_subset
    rng = np.random.default_rng(seed)
    demands = []
    for i, j in pairs:
        src, dst = gnodes[i], gnodes[j]
        distance = np.hypot((src.lg - dst.lg) * _DEMAND["longitude_km_per_degree"],
                            (src.la - dst.la) * _DEMAND["latitude_km_per_degree"])
        scale = 1.0 / (1.0 + distance / _DEMAND["distance_scale_km"]) if distance_scaling else 1.0
        noise = rng.normal(0.0, noise_std, len(elapsed)) if noise_std else 0.0
        noisy_profile = profile * (1 + noise) if multiplicative_noise else profile + noise
        rates = np.maximum(0.0, mean_kbps * 1000 * scale * noisy_profile)
        demands.append(demand(rates.tolist(), src, dst))
    return demands
