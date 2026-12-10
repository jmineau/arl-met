# Converters against HYSPLIT's data2arl programs

Each folder holds a small real input and the ARL file HYSPLIT's own `data2arl` program wrote
from it. `tests/test_data2arl.py` converts the input with `arlmet.converters` and compares
the two files in the normal test run. No HYSPLIT is needed: the programs of a HYSPLIT release
do not change, so the stored file is the reference.

## `era52arl/`: `from_era5` on pressure levels

ERA5 from the Climate Data Store (CC BY 4.0), 18 and 19 UTC on 18 July 2024, 37 to 44.25° N
and 118.5 to 111.25° W (30 by 30 cells at 0.25°), eight pressure levels (1000, 925, 850,
700, 500, 300, 200, 100 hPa; `z`, `t`, `u`, `v`, `w`, `r`) and 14 single-level fields.
A smaller grid cannot hold the index record (50 + nx * ny bytes).

| File | What it is |
|---|---|
| `pl.nc`, `sl.nc` | the CDS netCDF download, cut to the box, hours and levels with xarray (`sl.nc` is the instantaneous and the accumulated file merged) |
| `era52arl.arl` | `era52arl -ipl.grib -asl.grib` on the CDS GRIB download of the same request, cut to the same box, hours and levels |
| `era52arl.cfg` | its configuration: the default but for `numlev` and `plev` (with the default 37 levels the index record lists levels the file lacks) |

`era52arl.f` is the same file in HYSPLIT 5.3.2 and 5.4.2. It was built with gfortran 8.5 and
ecCodes 2.24.2 from `data2arl/era52arl/era52arl.f` and the library's `pak*.f`.

To make it again: download both formats, cut each GRIB message to the box (ecCodes: clone
the message, set `Ni`, `Nj`, the first and last grid point, and the values), keep the hours
with `grib_copy -w validityTime=1800/1900` (the accumulated fields' `dataTime` is the
forecast's start, not the valid hour) and the levels with `-w level=...`, then run
`era52arl` in a folder that holds `era52arl.cfg`.

14 of the 20 fields agree to float32 rounding. The other six differ where `from_era5` writes
what HYSPLIT reads and not what `era52arl` writes; the test undoes each difference and names it.

## `api2arl-era5/`: `from_era5` on model levels

ERA5 model levels from the Climate Data Store (`reanalysis-era5-complete`, GRIB2; CC BY 4.0),
18 and 19 UTC on 18 July 2024, the same box as `era52arl/`, model levels 130 to 137 (`t`, `u`,
`v`, `w`, `q`), and six instantaneous single-level fields (`sp`, `z`, `2t`, `10u`, `10v`, `tcc`;
GRIB1), the ones both programs convert.

| File | What it is |
|---|---|
| `ml.nc`, `sl.nc` | the GRIB messages cut to the box, hours and levels, opened with cfgrib and written to netCDF (the `GRIB_` attributes dropped) |
| `api2arl.arl` | `api2arl -i<hour>.grib` on each hour of the same cut GRIB messages (model and single levels in one file), the two hours' files joined |
| `api2arl.cfg` | its configuration, the default it writes when none is given |

`api2arl` here is `api2arl_v3.f` (the version for ECMWF hybrid levels; the same file in HYSPLIT
5.3.2 and 5.4.2), built with gfortran 8.5 and ecCodes 2.24.2 with the library's `pak*.f`. It
numbers the levels from the bottom by the order the messages come in and labels the n-th from
the bottom with model level 138 - n's value, so its input must be the lowest levels, without gaps.

Both files are made from the same GRIB values, so 8 of the 11 fields agree exactly. The
other three differ where `from_era5` writes what HYSPLIT reads and not what `api2arl` writes:
`SHGT` (geopotential times 0.1, not divided by g), `TCLD` (a fraction, not percent) and
`WWND` (no `DIFW` record, which holds what packing loses). The test undoes the first two and
names each; packed from different values, the three agree to two packing steps.
