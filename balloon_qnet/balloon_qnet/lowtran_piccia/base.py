from __future__ import annotations
from functools import lru_cache
from importlib import import_module
from threading import Lock
from typing import Any

import numpy as np
import xarray


_LOWTRAN_LOCK = Lock()  # The Fortran COMMON blocks are process-wide.


@lru_cache(maxsize=1)
def ensure_lowtran():
    """Load the native library or report how to build it."""
    try:
        return import_module(".lowtran7", __package__)
    except ImportError as error:
        raise ImportError(
            "LOWTRAN7 could not load. Build the native extension with "
            "the LOWTRAN command in the project README."
        ) from error


def nm2lt7(short_nm: float, long_nm: float, step_cminv: float = 20) -> tuple[float, float, int]:
    """Convert wavelength limits to inverse centimeters and count spectral samples."""
    if not (200 <= short_nm <= long_nm):
        raise ValueError("LOWTRAN wavelengths must be at least 200 nm and ordered.")
    if step_cminv < 5:
        raise ValueError("LOWTRAN spectral step must be at least 5 cm^-1.")
    short = 1e7 / short_nm
    long = 1e7 / long_nm
    return short, long, int(np.ceil((short - long) / step_cminv)) + 1


def loopangle(context: dict[str, Any]) -> xarray.Dataset:
    """
    loop over "ANGLE" when context["angle"] is a vector
    """
    angles = np.atleast_1d(context["angle"])
    TR = xarray.Dataset(coords={"wavelength_nm": None, "angle_deg": angles})

    for a in angles:
        c = context.copy()
        c["angle"] = a
        TR = TR.merge(lowtran(c))

    return TR


def lowtran(context: dict[str, Any]) -> xarray.Dataset:
    """Run LOWTRAN with its default atmosphere settings and the selected path."""
    context = {
        "time": None, "ird1": 0, "zmdl": 0, "p": 0, "t": 0,
        "wmol": [0] * 12, "h1": 0, "h2": 0, "iseasn": 0, "ivulc": 0,
        "icstl": 1, "icld": 0, "range_km": 0, "wlstep": 20,
        **context,
    }
    if len(context["wmol"]) != 12 or not np.isfinite(context["h1"]):
        raise ValueError("LOWTRAN requires 12 WMOL entries and a finite initial altitude.")
    wlshort, wllong, nwl = nm2lt7(context["wlshort"], context["wllong"], context["wlstep"])

    with _LOWTRAN_LOCK:
        Tx, _, Alam, _, _, _, irrad, sumvv = ensure_lowtran().lwtrn7(
            True,               # Enable Python interface
            nwl,                # wavelength sample count
            wllong,             # wavelength max
            wlshort,            # wavelength min
            context["wlstep"],  # wavelength step in cm-1
            context["model"],   # card1 atmosphere model (0-7)
            context["itype"],   # card1 path type (1-3)
            context["iemsct"],  # card1 execution type (0-3)
            context["im"],      # card1 scattering off/on (0-1)
            context["ihaze"],   # card2 aerosol type (0-10)
            context["iseasn"],  # card2 seasonal aerosol (0-2)
            context["ivulc"],   # card2 aerosol profile and stratospheric aerosol (0-8)
            context["icstl"],   # card2 air mass character (1-10) >> HAZE 3 ONLY
            context["icld"],    # card2 cloud and rain models (0-20)
            context["ird1"],    # activate optional card2C off/on (0-1) for custom path
            context["zmdl"],    # card2C altitude layer boundary [km]
            context["p"],       # card2C pressure layer boundary
            context["t"],       # card2C temperature layer boundary
            context["wmol"],    # card2C individual molecular species, see T11A p32
            context["h1"],      # card3 initial altitude [km]
            context["h2"],      # card3 final altitude [km] >> ITYPE 2 ONLY
            context["angle"],   # card3 initial zenith angle from h1 [deg]
            context["range_km"],  # card3 path length [km]
        )

    dims = ("time", "wavelength_nm", "angle_deg")
    return xarray.Dataset(
        {
            "transmission": (dims, Tx[:, 9][None, :, None]),
            "radiance": (dims, sumvv[None, :, None]),
            "irradiance": (dims, irrad[:, 0][None, :, None]),
            "pathscatter": (dims, irrad[:, 2][None, :, None]),
        },
        coords={
            "time": [context["time"]],
            "wavelength_nm": Alam * 1e3,
            "angle_deg": [context["angle"]],
        },
    )
