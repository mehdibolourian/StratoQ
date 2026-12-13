"""LOWTRAN transmission along horizontal and slant paths."""

from functools import lru_cache

import numpy as np

from .lowtran_piccia import lowtran
from config import CONFIG

_LOWTRAN = CONFIG["channel"]["lowtran"]


def _transmission(wavelength, ihaze, **path):
    spectrum = lowtran({
        "model": _LOWTRAN["model"],
        "iemsct": 0,
        "im": 0,
        "ird1": 1,
        "ihaze": ihaze,
        "wlshort": _LOWTRAN["wavelength_min_nm"],
        "wllong": _LOWTRAN["wavelength_max_nm"],
        "wlstep": _LOWTRAN["wavenumber_step_cm"],
        **path,
    }).squeeze()
    wavelengths = spectrum["wavelength_nm"].values
    index = np.nanargmin(np.abs(wavelengths - wavelength))
    return float(spectrum["transmission"].values[index])


def horizontal(altitude, distance, wavelength, ihaze=CONFIG["channel"]["optical"]["ihaze"]):
    """Return transmission for altitude/distance in km and wavelength in nm."""
    return _transmission(
        wavelength, ihaze, itype=1, zmdl=altitude, h1=altitude,
        range_km=distance, angle=0,
    )


@lru_cache(maxsize=65_536)
def slant(altitude_1, altitude_2, wavelength, zenith_angle, ihaze=CONFIG["channel"]["optical"]["ihaze"]):
    """Return transmission for altitudes in km, wavelength in nm and angle in degrees."""
    return _transmission(
        wavelength, ihaze, itype=2, h1=altitude_1, h2=altitude_2, angle=zenith_angle,
    )
