<div align=center>
<picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jmineau/arl-met/main/docs/_static/logo_dark.svg">
    <img alt="arl-met logo" src="https://raw.githubusercontent.com/jmineau/arl-met/main/docs/_static/logo.svg" width="160">
</picture>
</div>

<h1 align="center">arl-met</h1>

[![Tests](https://github.com/jmineau/arl-met/actions/workflows/tests.yml/badge.svg)](https://github.com/jmineau/arl-met/actions/workflows/tests.yml)
[![Documentation](https://github.com/jmineau/arl-met/actions/workflows/docs.yml/badge.svg)](https://github.com/jmineau/arl-met/actions/workflows/docs.yml)
[![Code Quality](https://github.com/jmineau/arl-met/actions/workflows/quality.yml/badge.svg)](https://github.com/jmineau/arl-met/actions/workflows/quality.yml)
[![codecov](https://codecov.io/gh/jmineau/arl-met/branch/main/graph/badge.svg)](https://codecov.io/gh/jmineau/arl-met)
[![PyPI version](https://badge.fury.io/py/arlmet.svg)](https://badge.fury.io/py/arlmet)
[![Python Version](https://img.shields.io/pypi/pyversions/arlmet.svg)](https://pypi.org/project/arlmet/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22900754.svg)](https://doi.org/10.5281/zenodo.22900754)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pyrefly](https://img.shields.io/badge/types-pyrefly-blue.svg)](https://pyrefly.org)

Read, write, subset, and sample NOAA ARL meteorological files.

`arl-met` provides a Python-first interface to the ARL packed meteorology
format used by HYSPLIT and related workflows. It supports:

- low-level record-preserving reads and writes through `File`, `RecordSet`, and `DataRecord`
- xarray Dataset reads and common-case writes through `open_dataset()` and `write_dataset()`, plus an xarray backend (`xr.open_dataset(path, engine="arl")`)
- downloading from NOAA's ARL archives (HRRR, NAM, GDAS, GFS, ...) with optional crop-on-download, and keeping a local mirror complete and checked against NOAA's MD5 list with `Archive.sync()`
- converting other models' output, opened with xarray, to ARL files (Python versions of HYSPLIT's `data2arl` programs): ERA5 on pressure or model levels with `converters.from_era5()` and as flex_extract writes it for FLEXPART with `converters.from_flex_extract()`, GFS and GDAS GRIB2 with `converters.from_gfs()`, DWD's ICON-EU and ICON-D2 on their lat/lon grids with `converters.from_icon()`, WRF output with `converters.from_wrf()`
- crop-before-unpack subset extraction with `extract_subset()`
- vertical helper functions such as `pressure()`, `z_agl()`, and `z_msl()`
- point sampling with `sample_points()`, from ARL files or from a converter's Dataset without writing a file
- joining files with `concat()` and `concat_by_time()` (e.g. 6-hourly into daily)
- finding damage that does not stop a file from opening (a time step written partway, a missing time step) with `File.check()`
- finding the files that cover a time window by their headers, not their names, with `catalog()`
- a cheap summary of one file (first time, time step, number of steps, grid, source, forecast hour, whether it is whole or truncated) from two index records and a `stat`, with `probe()`

## Status

arl-met is in **beta**. The core API is settled enough to build on, but it may
still change before 1.0; breaking changes are marked **Breaking** in the
[changelog](CHANGELOG.md).

## Installation

Install the core package:

```bash
pip install arlmet
```

Install the optional archive-download dependencies:

```bash
pip install "arlmet[archives]"
```

Wheels are published for Linux (x86-64), macOS and Windows; installing from source (an
sdist, or a platform without a wheel) needs a C compiler. To work on arl-met
itself, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick examples

Open an ARL file as a Dataset:

```python
import arlmet

ds = arlmet.open_dataset("met.arl")
print(ds)

# or through xarray, e.g. to get dask-backed arrays (needs dask: pip install dask)
import xarray as xr
ds = xr.open_dataset("met.arl", engine="arl", chunks={"time": 1})
```

Extract a subset without unpacking the full file first:

```python
import arlmet

arlmet.extract_subset(
    "met.arl",
    "subset.arl",
    bbox=(-114.0, 39.0, -110.0, 42.0),
    levels=[0, 1, 2],
)  # returns the output path (a pathlib.Path)
```

A `bbox` is in degrees unless `bbox_crs=` names its coordinate system (`bbox_crs="EPSG:32612"` for UTM 12N meters).

Download a day of HRRR, cropped to a box as each file arrives (needs the `archives` extra):

```python
from arlmet.archives import HRRRArchive

files = HRRRArchive().fetch(
    "2024-07-18 00:00", "2024-07-19 00:00", dest_dir="./met", bbox=(-114.0, 39.0, -110.0, 42.0)
)
```

The [user guides](https://jmineau.github.io/arl-met/stable/user-guides.html) cover the
rest: converting other models' output, joining files, sampling points, vertical
coordinates, checking files and writing them.

## Resources

Documentation is available at https://jmineau.github.io/arl-met/

Useful ARL/HYSPLIT references:

- [HYSPLIT User Guide](https://www.arl.noaa.gov/wp-content/uploads/documents/reports/hysplit_user_guide.pdf) for the broader model and file-format context.
- [HYSPLIT meteorology page](https://www.ready.noaa.gov/hysplitusersguide/S141.htm) for the ARL meteorology format overview.
- [READY archive](https://www.ready.noaa.gov/archives.php) for the available meteorology archives.
- [GDAS1 packing notes](https://www.ready.noaa.gov/gdas1.php) for a concrete example of ARL packing behavior.

Related project:

- [ARLreader](https://github.com/martin-rdz/ARLreader), which focuses on GDAS1 files, while `arl-met` targets a broader ARL/xarray workflow.

## Release notes

See [CHANGELOG.md](CHANGELOG.md) for release history.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development
setup and contribution guidelines.

## Use of AI coding agents

This project is developed with the help of AI coding agents, directed and
reviewed by the maintainer, who owns the design and the science.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
