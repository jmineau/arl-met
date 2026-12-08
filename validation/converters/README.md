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
