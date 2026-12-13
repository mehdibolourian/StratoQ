# ERA5 inputs

These NetCDF subsets contain hourly ECMWF ERA5 reanalysis on the 0.25° grid over northeastern Ontario. Longitude is in degrees east on the −180° to 180° convention. Variables retain ERA5 physical units and each file contains one UTC day of reanalysis.

- `era5_wind_*.nc` contains horizontal wind components `u` and `v` at 100, 70, 50, and 30 hPa for 10 April, 5 May, 25 May, 20 June, and 15 July 2025. The region spans 45.5°N to 49.75°N and 84°W to 78.5°W. These files also include the following day at 00:00 UTC for interpolation. Values are decoded regional subsets of the original packed NetCDFs in the public ARCO ERA5 pressure-level archive. [ERA5 pressure-level reanalysis](https://doi.org/10.24381/cds.bd0915c6) · [ARCO ERA5 pressure-level files](https://console.cloud.google.com/storage/browser/gcp-public-data-arco-era5/raw/date-variable-pressure_level/2025)

- `era5_weather_*.nc` contains total precipitation `tp` (m), snowfall `sf` (m water equivalent), and total cloud cover `tcc` (fraction) for 20 January, 5 April, and 10 July 2025. The region spans 45.75°N to 49.75°N and 84°W to 78.5°W. These files also include the following day at 00:00 UTC for interpolation. [ERA5 single-level reanalysis](https://doi.org/10.24381/cds.adbb2d47) · [ARCO ERA5 hourly Zarr](https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/.zmetadata)

Contains modified Copernicus Climate Change Service information 2025. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. [Copernicus licence](https://cds.climate.copernicus.eu/licences/licence-to-use-copernicus-products) · [ARCO ERA5 provenance](https://github.com/google-research/arco-era5#how-to-cite-this-work)
