# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and versions
follow [PEP 440](https://peps.python.org/pep-0440/). Pull requests leave this
file alone: the entries are written at release (`just changelog` drafts them).

## [Unreleased]

### Changed

- **Breaking: a subclass of `Archive` that sets `name` is no longer added to `ARCHIVES` when it is defined.** `ARCHIVES` and `get_archive` hold the ten archives arlmet ships. (#321)
- `pressure_level_dataset` in the converters' private module takes `labels` as a required argument; `ensure_timestamp` no longer takes `floor=`. Neither is public. (#321)

### Fixed

- `sample_points` accepts a `time` column whose times carry different UTC offsets (local times across a daylight saving switch): each is converted to UTC. It raised `ValueError: Mixed timezones detected`.

## [0.1.0b16] - 2026-11-29

### Added

- `open_dataset` and `extract_subset` take an open `File` as well as a path; a `File` passed in stays open. (#346)
- `sample_points(file_levels=True)` samples at heights on the file's own levels, which `model_top=None` used to mean. It raises with `model_top` or `internal_grid`, and has no effect at pressures or native levels. (#348)
- Writing a uniform field whose value is smaller than the packing precision (such as 0.005 at a precision of 0.01) warns with `ARLFormatWarning`, naming the variable, level and time. (#347)

### Changed

- **Breaking: `File.sample_points`, `File.to_dataset`, `File.extract_subset` and `File.create_grid` are gone.** Call `arlmet.sample_points(file, ...)`, `arlmet.open_dataset(path, ...)` and `arlmet.extract_subset(path, dest, ...)`; to set a grid, assign `file.grid` or pass `grid=` to `File`. (#341)
- **Breaking: `arlmet.collection` is gone, with `File.variables` and `RecordSet.variables`.** `"NOPE" in f.variables` was true for every name. Use `open_dataset(f)["TEMP"]`. (#331)
- **Breaking: every function that writes a file keeps an existing output by default.** `extract_subset`, `concat` and `concat_by_time` now default to `overwrite=False`, and `write_dataset` takes `overwrite=False` and returns the output `Path`. Pass `overwrite=True` to replace a file. (#342)
- **Breaking: `sample_points`' `model_top` defaults to `None`, which means 25000 m at heights, not the file's own levels (use `file_levels=True`).** Passing `model_top` at `z_kind="pressure"` or `"native"` warns and is ignored, instead of raising. (#348)
- **Breaking: `catalog` no longer takes `cache_dir=`.** The table is kept beside the folder's files when the folder is writable, so every program reading it shares one table; otherwise in your user cache, which `ARLMET_CACHE_DIR` moves. (#356)
- **Breaking: the level coordinate of a hybrid (flag 4) file is named `hybrid`, not `sigma`.** Its values are the pressure offset in hPa plus the sigma, so it no longer carries `units` or the CF `standard_name`; the whole part is the offset and the fraction is the sigma. `write_dataset` reads the new coordinate as before. (#333)
- **Breaking: `TerrainAxis.to_height_agl()` needs `terrain=` (`SHGT`).** `z_agl()` and `to_height_agl()` put a terrain-following (flag 3) level at `Z* (1 - SHGT / 20000)`, as `sample_points` and HYSPLIT do, instead of at the stored `Z*`. (#334)
- **Breaking: `Archive.fetch` and `sync` include the file holding the time step at or after a window's end,** as `Catalog.covering` does, so a window ending after a file's last time step takes the next file too. `covering` and `missing` accept a start after the end, as `fetch` does.
- `sample_points` on a terrain-following (flag 3) file at `z_kind="pressure"` interpolates `PRES` and refuses a file without it; before, it returned each point's own `z` as its pressure. (#339)
- `sample_points` and `write_dataset` errors say what went wrong and what to do: a variable the files lack (listing those they hold), an index record too large for one record, and `z_kind="msl"` without `SHGT`. (#351)

### Fixed

- `open_dataset` names each DIF record in its parent's `attrs["diff"]`, so `write_dataset` writes it again and a round trip no longer loses precision.
- `sample_points` at native levels uses `PRSS` for the pressure at level 0 of a pressure-level file (it read 0 hPa), and interpolates the pressure in ln p there, as HYSPLIT does. (#340)
- `sample_points` at native levels above level 1 of a hybrid file no longer needs `PRSS`. (#352)
- `concat` and `concat_by_time` refuse inputs that leave a gap in the time steps, which HYSPLIT stops reading at.
- `from_wrf` counts forecast hours from the simulation's start, and caps them at 999 as HYSPLIT does, so a run of more than 41 days can be written. (#335)
- `z_agl()` reads `THET` for a file without `TEMP`, as `sample_points` does. (#332)
- A string `drop_variables` in `open_dataset` is one name, not a list of characters. (#336)

## [0.1.0b15] - 2026-11-26

### Added

- `sample_points` takes a run's own internal grid as `internal_grid`.

### Changed

- `sample_points` reads each field once per time step and builds each grid point's column once, not once per point; a lazy Dataset reads one slice per field to find its levels, not every time step.
- A reversed latitude or level axis is turned with a view instead of copying every field in the converters.
- `from_gfs` and `from_icon` share their step and surface handling; internal refactors in `archives`, `xarray` and `write_dataset`.

### Fixed

- A time step earlier than one already written is refused, as HYSPLIT reads them in file order. (#272)
- Cropping without a bbox copies a record named `NULL` as missing, as the reader takes it. (#273)
- `pressure` and `z_agl` of a Dataset holding some of a file's levels. (#274)
- `sample_points`: a variable at one level above the ground starts from the ground, not the same at every height. (#275)
- `from_flex_extract` puts a global grid on 0 to 360 instead of refusing it. (#278)
- `concat_by_time` converts a time-zone-aware start or end to UTC.
- `write_dataset` refuses a Dataset whose levels are not in order, as they are written in Dataset order.
- `from_wrf` writes the first `TPP1` as missing when the files start mid-run.
- The converters accept a single pressure or model level given as a scalar coordinate, `from_gfs` included for pressure-level fields.
- Internal levels follow HYSPLIT 5.4.0 and later, whose `metlvl` table has 8.88 m/hPa at 900 hPa and up.

## [0.1.0b14] - 2026-11-24

### Added

- `Catalog.covering(start, end, missing_ok=True)` returns the files for the valid times that are held, without raising for the rest; `missing()` lists those, so a caller can find them elsewhere. (#249, #250)
- A folder's first catalog is built by one process. The first to have files to open takes a lock folder beside the cache (`<cache>.lock`); the others, such as the tasks of a job array, wait, then read the table it saved and open only what is still missing. A lock whose cache has not changed for 5 minutes is taken over. (#249, #250)
- A read-only folder's catalog starts from the table its maintainer saved beside the files (`.arlmet-catalog.csv`, or `-recursive`): a file whose size and modification time match its row is not opened again, and rows in your own cache win. Whoever syncs a shared archive keeps it current by running `arlmet.catalog(folder)` as the last step.

### Changed

- **Breaking: `arlmet.inventory` is now `arlmet.catalog`**, and `Inventory` is `Catalog` (the module is `_catalog`; the guide is `cataloging`). "Inventory" collides with emission inventories. The cache file is `.arlmet-catalog.csv` (and `-recursive`) and the user cache folder `arlmet/catalog`; a cache under the old name is not read, so the first call after upgrading reads every file again. No alias. (#249, #250)
- A catalog skips copies set aside: names ending in `.bad`, `.partial` or `.lock`, or holding `.lock.`, as well as hidden names and backups. Hard links to one file are one row. (#249, #250)

## [0.1.0b13] - 2026-11-20

### Added

- `converters.from_flex_extract(datasets)` reads the `EAyymmddhh` files flex_extract writes for FLEXPART: fluxes stay rates, every field goes on one longitude axis, `USTR` comes from the surface stress as FLEXPART makes it, `TPP1` from `lsp + cp`, and the lowest 99 model levels are kept. (#243, #245)

### Fixed

- An ARL record's header numbers its level in two characters, so a file holds at most 99 levels above the surface. `File` (write mode), `write_dataset` and `Header.tobytes` now say so before writing, instead of failing partway through with "Header serialization produced 51 bytes". `from_era5` raises for more than 99 model levels, and its message and the converting guide name model levels 39 to 137. (#244, #246)

## [0.1.0b12] - 2026-11-19

### Added

- `internal_levels` takes a Dataset in `open_dataset`'s layout, such as a converter's output, as `sample_points` does. (#241, #242)
- `from_gfs` takes a `bbox` and crops each field as it reads it, and writes `PBLH` from NCEP's HPBL. cfgrib drops HPBL from GFS forecast files, so `GFS_HPBL` holds the GRIB numbers to open it on its own, as `filter_by_keys` and `read_keys`. (#241, #242)

## [0.1.0b11] - 2026-11-19

### Added

- `sample_points` takes a Dataset in `open_dataset`'s layout, such as a converter's output, and samples it as the file `write_dataset` would write, without writing one. A field counts as stored when its variable and level hold data at any time step, as `write_dataset` decides it. (#239, #240)

### Changed

- The package has a logo, a favicon and a link preview in the README and the docs, and the tooling follows python-template v1.4.0. (#238)

## [0.1.0b10] - 2026-11-14

### Added

- `internal_levels(file, *, model_top=25000.0)` returns `InternalLevels`, HYSPLIT's internal vertical levels for a run: the levels `sample_points` reads on at heights with the same `model_top`. It holds `heights` (above ground at 0 m terrain), `zmdl` and `zmdlt`, and `scale(terrain)` and `heights_at(terrain)` give the levels above any ground height, so a caller can sample at exactly HYSPLIT's levels. (#234, #235)
- The `wrf27km` archive (`WRF27kmArchive`): NOAA ARL's 27 km WRF over North America, daily files of hourly steps from 1980, with time-averaged winds (`kind="avg"`, the default, to the end of 2023) or instantaneous winds (`kind="inst"`).

### Changed

- **Breaking: each public name has one home.** `Header`, `IndexRecord`, `LvlInfo` and `VarInfo` are imported from `arlmet.record`; `pack`, `unpack` and `calculate_checksum` from `arlmet.packing`; `arlmet.index(folder)` and `DirectoryIndex` are now `arlmet.inventory(folder)` and `Inventory` (cache file `.arlmet-inventory.csv`; an old `.arlmet-index.csv` is ignored). The modules whose names `arlmet` already gives are private (`arlmet.file`, `arlmet.ops`, `arlmet.xarray`, ... become `_file`, `_ops`, `_xarray`): import those names from `arlmet` or `arlmet.converters`. `arlmet.vertical.R_D` and `G` join its `__all__`. (#216, #217)
- **Breaking:** `Archive.sync(start=None, end=None, *, dest_dir, ...)` takes its arguments in `fetch`'s order, and `dest_dir` is keyword-only: `sync("/data/hrrr", start="2024-07-01", end="2024-07-31")` becomes `sync("2024-07-01", "2024-07-31", dest_dir="/data/hrrr")`. (#227, #229)
- **Existing `pressure` results change.** `sample_points(z_kind="pressure")` follows the rule sampling at heights follows: the column starts at the ground, a pressure below the ground (at or above `PRSS`) is NaN, and values between levels are linear in ln p. Near the ground on pressure-level files values move by about 2 K (775 hPa at 100E 40N in NOAA's July 2020 reanalysis file: 286.92 K before, 284.84 K now), elsewhere by tenths. A pressure-level file without `PRSS` raises at pressures. (#214, #215)
- Faster, with the same bytes and values: packing and unpacking are in C, and reads and writes make fewer copies. Cropping a western-US HRRR file takes about 12 s instead of 40 s, a CONUS crop of GFS 0.25° about 2.4 s instead of 6.4 s, and loading a whole GFS 0.25° file 40 s instead of 57 s. Writing a field with an infinite value raises an error that names the field. (#218, #221, #222, #223, #224, #226, #231)

## [0.1.0b9] - 2026-11-10

### Added

- `arlmet.converters` makes ARL files from other models' output, each following the HYSPLIT converter it is named for: `from_era5` (ERA5 on pressure levels, as `era52arl`, and on model levels as HYSPLIT's hybrid levels, as `api2arl`), `from_gfs` (GFS and GDAS GRIB2 on pressure levels), `from_wrf` (WRF-ARW output, as `arw2arl`, with `winds="averaged"` for the mass-coupled averaged winds, as `arw2arl -c2`) and `from_icon` (DWD's ICON-EU and ICON-D2 forecasts on their lat/lon grids). (#161, #169, #177, #178, #179, #181)
- `extract_subset`, `File.extract_subset`, `concat` and `concat_by_time` take `overwrite=`. With `overwrite=False` an existing output is returned as it is, without reading the inputs, so a rerun after a failure writes only the missing crops or bins. The default is `True`: nothing changes for existing callers. (#201)
- Datasets from `open_dataset` and the converters, and the DataFrame from `sample_points`, carry the version that made them in `attrs["arlmet_version"]`; `sample_points` at heights also records its `model_top`. (#190, #211)

### Changed

- **Calls that used to write a wrong file now raise.** The files they wrote were valid ARL but not what the arguments asked for:
  - `write_dataset` refuses a `lat`, `lon`, `x` or `y` that disagrees with the `arl_grid` coordinate, a vertical axis that disagrees with the Dataset's coordinate, and a Dataset whose `lat`, `lon`, `y` or `x` does not increase (a north-up Dataset used to be written with every value on the wrong grid point; sort it first). (#170, #207, #209)
  - `extract_subset` requires `levels` to include level 0 and to hold integers; leaving out level 0 renumbered the lowest kept level into the surface and `open_dataset` lost that level's data. (#210)
  - A variable name that is not four characters is refused. (#203)
  - `concat` and `concat_by_time` refuse inputs with different source IDs. (#204)
  - `create_datarecord` refuses data of the wrong shape, and a masked array's masked cells are taken as missing (NaN) instead of the fill value under the mask; a fully masked field is written as a missing record and a partly masked one is refused. (#175, #208)
  - Times before 1940 or after 2039, which a two-digit year cannot hold, are refused; they used to be written and read back in another century. (#176)
  - A zero-byte file raises `ARLFormatError`, and writing no time steps is refused. (#174)

### Fixed

- The header writes `@` for a grid axis under 1000 beside one over it, as HYSPLIT reads the grid characters. (#180)
- A Dataset from `open_dataset` can be copied and pickled after data has been read. (#171)
- `sample_points` and `DirectoryIndex` convert time-zone-aware times to UTC, and `open_dataset` reads a time-zone-aware time coordinate without pandas' deprecation warning. (#172, #199)
- `concat_by_time` skips hidden files. (#205)
- Error messages name the bbox, the grid's extent, `dest` and `z_msl` they refer to. (#200)

## [0.1.0b8] - 2026-11-05

### Added

- `window_from_bbox`, `extract_subset`, `open_dataset`, `File.extract_subset`, `File.to_dataset` and the xarray backend take `bbox_crs=`, the CRS the bbox is in (`"EPSG:32612"`, a PROJ string, `grid.crs`, ...). The box is then `(xmin, ymin, xmax, ymax)` in that system's units, and the window is the smallest rectangle of cells holding every point of the box on the grid, found from its outline as on a projected grid. `None`, or a CRS equal to EPSG:4326, keeps the degree rules unchanged. (#21, #159)
- Rotated Lambert conformal and polar stereographic grids (`orientation != 0`) no longer raise: the grid is turned as HYSPLIT's `stcm1p` turns it, and its coordinates, crops, sampled points and earth-relative winds follow. `Grid.crs` stays a plain PROJ CRS whose x and y are the grid's axes. A rotated Mercator grid still raises `NotImplementedError`; a lat/lon grid ignores `orientation`, as HYSPLIT does. (#20, #157)
- A bbox with `west > east` crosses the dateline on projected grids too, as it already did on lat/lon grids: `(170, 50, -170, 60)` is the box `(170, 50, 190, 60)`. (#25, #158)

### Changed

- **Existing `agl` and `msl` results change for terrain-following (flag 3) files.** `sample_points` at heights reads a flag 3 file as a HYSPLIT run does: a stored level Z* sits at Z* (1 - zsfc / 20000 m) above the ground (`ZMDL` for RAMS), each column starts at the ground (`PRSS`, else an estimate from `SHGT`; `T02M`, else adiabatic; `U10M`), and every variable, pressure included, is linear in height. The default `model_top` now applies to flag 3 files, and passing `model_top` for one no longer raises. `model_top=None` gives the previous reading of the stored levels. (#153, #155)
- NaN and unmatched infinite longitudes in a bbox raise the same `ValueError` on projected grids as on lat/lon grids, and `(-inf, 0, 0, 90)` holds every longitude on a projected grid too. (#158)

### Fixed

- The index record writes a level height of 10000 or more with a decimal point (`"11000."`, as HYSPLIT's F6.0 writes it). It wrote `" 11000"`, which HYSPLIT reads as 110.00. A value too large to fit with a point raises. Only flag 3 files have level values this large. (#154, #156)
- The `meridian_convergence` docstring states its sign the right way round. (#157)

## [0.1.0b7] - 2026-11-04

### Added

- `probe(path)` summarizes an ARL file from its first two index records and its size: the first time, the step, the number of steps, the grid, the source, the forecast hour, and whether the size is a whole number of time steps. It is cheap enough to run on every file of an archive, and assumes every time step is as long as the first, so `File.check` is still what finds damage further in. (#149)

### Changed

- **Existing `agl` and `msl` results change to follow HYSPLIT.** `sample_points` at heights (`z_kind="agl"` or `"msl"`) now reads HYSPLIT's own internal levels, with a new keyword `model_top` (the run's top of model domain, default 25000 m, PYSTILT's `z_top`): terrain-following sigma levels, linear between them, the first level's value below 10 m (5 m on the finest grid), and `TEMP`, `UWND`, `VWND` and pressure extrapolated above a file's top (they were NaN). On the files checked the values move by up to 4.6 K, 3.5 m/s and 1.9 hPa below 5 km, the largest below 10 m: about 1 hPa lower pressure and `TEMP` up to 4.6 K (HRRR); the means are 0.6 K, 0.3 m/s and 0.8 hPa at most. A run with a top other than 25000 m passes it as `model_top`. `model_top=None` gives the previous values (each grid point's column read at the point's own height, between the file's own levels). `"pressure"` and `"native"` and terrain-following (flag 3) files are unchanged; passing `model_top` for them raises `ValueError`. (#144, #151)
- Heights use HYSPLIT's constants, R = 287.04 and g = 9.80616, where they used 287.05 and 9.80665, so every height from `hypsometric_z_agl` moves by 1.5e-5 of itself. `arlmet.vertical.R_D` and `G` change with them. (#152)

## [0.1.0b6] - 2026-11-03

### Added

- `Archive.step` gives the time between the time steps of an archive's files (one hour for HRRR, three for NAM12), so a caller can tell which met step a time falls on. (#129)

### Changed

- **Breaking:** `extract_subset(variables=[...])` and `File.extract_subset` raise `ValueError` when `variables=` names a variable the file does not hold. The message lists every unknown name and the variables the file holds. They used to drop an unknown name without a word, and a selection of only unknown names wrote a zero-byte file that `File.check()` called clean. Names are matched as the file spells them, so `"uwnd"` raises. A `DIF*` name the file holds is a valid name. (#128)
- `sample_points` at heights (`z_kind="agl"` or `"msl"`) interpolates each of the four surrounding grid points' columns to the height first and then blends them, as HYSPLIT does. Values between grid points change, by up to 2 K and 1 m/s near the ground on a 27 km grid. A grid point whose column ends below the height is left out and the others' weights are rescaled. Sampling at pressures and native levels is unchanged. (#117)
- `fetch` no longer replaces a file that is already there unless `overwrite=True`: on NFS, replacing it gave a reader on another node `Stale file handle`. Several `fetch` calls for one file download it once; the others wait for that download, and take over if it stops making progress for five to six minutes. (#146)

### Fixed

- A lat/lon bounding box counts longitudes modulo 360, so 180 and -180 are one meridian: an east edge at 180 keeps the 180 column, and a box may reach past 180 (`(170, 190)` and `(170, -170)` select the same columns). (#138)
- A lat/lon row within a millionth of a cell of a bounding box's north or south edge counts as on it, as a column does at the east and west edges. When the grid spacing is not exact in binary (0.1, 0.05, 0.3 degrees), rounding used to decide whether the edge row was kept, and a box one cell high could raise "does not intersect" with its row inside it. (#148)
- Cropping a projected grid to a bounding box keeps the whole box, not only the window between the box's south-west and north-east corners. (#139)
- Sampling a projected grid's edge nodes at their own longitude and latitude gives their values. (#140)
- `paths_for_range` and `fetch` name files by UTC when given time-zone-aware times. (#137)
- A record's label holds `min(hour, 99)`, and the index record holds the full forecast hour. (#136)
- Sampling walks a column in level order at heights, as HYSPLIT does, where the first level is below the ground. (#113)
- Sampling reads WRF winds where the staggered grid holds them (#114), and decouples mass-coupled WRF winds and takes `TEMP` from `THET`, as HYSPLIT does. (#115)
- Sampling raises the documented `ValueError` when a file has no `SHGT` and terrain is needed. (#110)
- The pyproj, typing_extensions and xarray floors are raised so the package works on NumPy 1.x. (#112)

## [0.1.0b5] - 2026-10-28

### Added

- `Archive.sync(dest_dir)` keeps a local mirror of a NOAA archive complete and checked. It reads NOAA's `listing.md5.txt` for the product and downloads each listed file that is missing (from S3 by default; `mirror="ftp"` or `"http"`), hashing it as it streams and moving it into place only when its MD5 is NOAA's. Files already in the folder are found by name anywhere below it, so a mirror in another layout is adopted rather than downloaded again. What it learns is kept in `arlmet-manifest.tsv` in the folder (each file's MD5, NOAA's MD5, size, modification time and path), so a later run reads only files that are new or changed. A file NOAA has corrected since is downloaded again; a local file whose MD5 is not NOAA's is reported on every run and left alone; nothing is deleted. A lock stops a second run on the same folder, `start=` and `end=` limit the run to a time window, and `dry_run=True` changes nothing. It returns a `SyncResult` listing the files downloaded, adopted, unchanged, mismatched and failed (#103)

### Changed

- **Breaking:** `forecast_hour` in the Dataset from `open_dataset` moved from `data_vars` to `coords`: it is a `forecast_hour(time)` coordinate, each time step's index-record forecast hour, so it no longer shows up among the variables and it survives arithmetic (`ds + 1`). `write_dataset` reads it from the coordinates and writes it into the index record and every data record of that time step; a Dataset that holds it as a data variable (saved by an earlier version) raises `ValueError` (`ds.set_coords("forecast_hour")` converts it). A data record's own forecast hour, which can differ from its index record's, is still not represented in the Dataset: HYSPLIT reads a data record's forecast hour only as the missing flag, and the hour it uses is the index record's. `DataRecord.forecast` reads it, and `File` writes it (#40)

- `write_dataset` gives every time step the same records: a (variable, level) that holds data at any time step is written at every time step, and where its slice is entirely NaN (as a record flagged missing in the source reads) it is written as a record flagged missing, as HYSPLIT's `pakini.f` writes one (forecast hour -1, no values, checksum 0), which HYSPLIT skips. It used to write no record for any all-NaN slice, so `write_dataset(open_dataset(...))` of a file with a missing record dropped it, and that time step had fewer records than the others. A (variable, level) that is NaN at every time step still gets no record. Finding which slices hold data takes one pass over the values before writing, so a lazy Dataset reads each slice twice (#98)

## [0.1.0b4] - 2026-10-22

### Added

- `arlmet.index(folder)` finds meteorology files by reading their headers instead of by a file-name pattern. It opens each file in a folder once (`recursive=True` reads every folder below it too, as a copy of NOAA's `YYYY/MM/` layout needs) and returns a `DirectoryIndex`: a table of each file's source, grid, first and last valid time and time step, cached in a CSV file (beside the files when that folder is writable, else in `$ARLMET_CACHE_DIR` or the user cache folder) and read again only for files that are new or changed. Links to files are followed, and each real file is one row, shown by its real path; a link that cannot be followed is a row with its error. `DirectoryIndex.covering(start, end)` returns the files that hold every valid time a window needs, from the one at or before its start to the one at or after its end, and `DirectoryIndex.missing(start, end)` the valid times no file holds; `covering` raises `ValueError` naming the missing times, or naming both files when two hold the same time. Files that are not ARL, are damaged, or whose time steps are not evenly spaced are listed with the reason in an `error` column and are not used (#43)

- WRF hybrid files (vertical flag 5, which HYSPLIT's `arw2arl` writes for a WRF run with `hybrid_opt=2`) open, crop, rewrite and sample; they used to raise `ValueError: Unsupported vertical flag 5` everywhere. The new `WrfAxis` holds WRF's mass-level eta (an `eta` coordinate in `open_dataset`) and the model-top pressure (`offset`). Eta gives pressure only with WRF's hybrid coefficients, which `arw2arl` writes to a side file and not to the ARL file, so, as in HYSPLIT, pressure is the `PRES` field: `pressure()` returns it and `WrfAxis.to_pressure()` raises `ValueError`. `z_agl()`, `z_msl()` and `WrfAxis.to_height_agl()` integrate hypsometrically from `PRSS` through `PRES` with `TEMP`, and `sample_points` uses the same for `z_kind="pressure"`, `"agl"` and `"msl"`. `VerticalAxis.to_height_agl()` takes a new `pressure=` argument for it, which `SigmaAxis` also uses and the other axes ignore (#19, #66)

- Files with several `DIF*` records in a row after one data record open and read: `DataRecord.read()` (and `open_dataset`) adds each to the record in stream order, in float32, as HYSPLIT's reader does (`(parent + DIF) + DIF`). They used to be refused. An uncropped `extract_subset` copies every one byte for byte; a crop or a rewrite writes the same `DIF*` records after each parent, with values that agree within the DIFs' precision. `RecordSet.create_datarecord(diff=)` and `File.add_record(diff=)` take several names (`diff=["DIFW", "DIFW"]`): each DIF holds what packing left after the parent and the DIFs before it. An index record that lists the same `DIF*` name twice on a level is read as written; a level that lists any other variable twice raises `ARLFormatError` (#24)

### Changed

- **Breaking:** `concat()` and `concat_by_time()` have no `sort` argument: the output always holds its time steps in valid-time order, since HYSPLIT finds a time step by its position in the file. Each time step is still copied byte for byte (#80)

- **Breaking:** the index-record module `arlmet.index` is now `arlmet.indexrecord` (`from arlmet.indexrecord import IndexRecord, LvlInfo, VarInfo`), and `arlmet.index` is the new function that indexes a folder. `arlmet.IndexRecord` is unchanged (#43)

- **Breaking:** `DataRecord.diffs` (a tuple, empty when there is none) replaces `DataRecord.diff` (one record or `None`), since a record can have several `DIF*` records. `LvlInfo.variables` (in `IndexRecord.levels`) is a list of `(name, VarInfo)` pairs in stream order instead of a dict, so it can hold a repeated `DIF*` name (#24)

- **Breaking:** `RecordSet.create_datarecord(diff=)`, `File.add_record(diff=)` and `write_dataset` (`attrs["diff"]`) raise `ValueError` for a `DIF*` name that HYSPLIT's name table does not pair with the parent at its level, such as `diff="DIFW"` on `TEMP`, or on `WWND` at the surface; the message names the parents it allows. A reader would not pair such a DIF with that parent, so write and read now follow one rule. A `DIF*` name no longer has to stay with one parent name across the file (`DIFW` can go with `WWND` on one level and `DZDT` on another). `extract_subset` raises `ValueError`, before writing anything, when `levels` leaves out level 0 and so would move a record with `DIF*` records to the surface, where they would correct nothing (HYSPLIT's `xtrct_grid` always keeps level 0) (#62)

### Fixed

- A lat/lon crop (`extract_subset` with a bbox, `open_dataset(bbox=)`) across a global grid's seam (0 E on GDAS, GFS and the reanalysis, which start at 0 E; 180 on a grid that starts at 180 W) holds only the box's columns. It used to keep all 360 degrees of the box's latitudes: `bbox=(-10, 40, 10, 60)` on a 1-degree grid gave 360 columns instead of 21. The crop's columns run from the box's west edge across the seam (`Grid.window_from_bbox` returns a `GridWindow` whose `x_stop` passes the grid's `nx`, and `DataRecord.read(window=)` reads it in that order), and its header is the one HYSPLIT's `xtrct_grid` writes (`sync_lon = 350`, `pole_lon = 370`); `xtrct_grid`'s own values east of the seam come from the next column. A box that selects columns at both ends of a lat/lon grid short of 360 degrees raises `ValueError` instead of keeping every column between them (#83)

- A crop of a projected grid (`extract_subset` with a bbox, and `open_dataset(bbox=)`) puts its cells where the source file puts them. It used to give the crop a new sync point, the latitude and longitude of its corner cell, which the index record stores to 0.01 degree for a longitude past 100 degrees, so the whole crop moved by up to 0.15 cells (450 m on HRRR's 3 km grid) in HYSPLIT and in arlmet; HYSPLIT's `xtrct_grid` does the same. The crop now keeps the source's `sync_lat`/`sync_lon` and moves only `sync_x`/`sync_y`, the grid point the sync point sits at, by the crop's start (for a crop of HRRR from row 328: `sync_y = -326`). HYSPLIT's map routines read it so. A lat-lon crop's sync point is still its corner cell, which HYSPLIT requires there (#78)

- `sample_points(..., z_kind="agl")` and `"msl"` on pressure-level files (vertical flag 2) start each column at the ground and leave out the levels at or below it, as HYSPLIT's `prfprs` does. Over high ground the lowest pressure levels are below the surface, with values the model extrapolated there; they all got height 0, so a point near the ground was interpolated from one of them: on NAM 12 km at Ogden, `TEMP` at 10 m above ground read 306.1 K where HYSPLIT has 294.8 K. The ground takes `T02M` (or `TMPS`), `U10M`/`V10M` and `PRSS` (level 1's values without them), so a point under the first level at a low site is no longer NaN. `TEMP` and winds now agree with the compiled `prfprs` within 0.001 on NAM12 and GDAS columns. `"msl"` on these files now needs `SHGT` too. Sigma and hybrid files (HRRR) sample as before (#81)

- `File.check()` walks the time steps in file order, as HYSPLIT does, and reports a time step repeated or out of order on disk. It used to test the spacing of the sorted `File.times`, so a file with a time step repeated byte for byte (as about nine NOAA HRRR archive files have) or written out of order passed, while HYSPLIT stops on it ("meteorological data time interval varies") or reads each later hour as the one before (#80)

- `concat()` writes the time steps of its inputs in valid-time order, each once. Inputs whose hours interleave used to be appended file by file (00 02 04 01 03 05), and an input that repeats a time step byte for byte passed its copy through, so HYSPLIT stopped on the output or read the wrong hours (#80)

- `sample_points(..., z_kind="agl")` and `"msl"` on pressure-level files (vertical flag 2) interpolate pressure as `ln p`, linear in height, as HYSPLIT's `prfprs` does, and as sigma and hybrid files already did: halfway through a 1000 to 900 hPa layer the virtual `"pressure"` reads 948.7 hPa, the geometric mean, where it read 950. On NAM 12 km and GDAS columns it now agrees with the compiled `prfprs` within 0.0006 hPa (it was up to 0.5 hPa off). Sampling at pressures or native levels is unchanged, and terrain-following files (flag 3) stay linear, as HYSPLIT's `prfter` is (#94)

- WRF files (vertical flag 5) find heights as a sigma file with `PRES` does, as HYSPLIT's `prfsig` does for a flag-5 file without WRF's hybrid coefficients: from the ground at `PRSS` and `T02M` (else `TMPS`, else the first level's `TEMP` brought down adiabatically from its eta), with the virtual temperature (`SPHU` or `RELH`), and in `sample_points` level 0 is the ground and pressure is interpolated as `ln p`. Before, the heights used `TEMP` alone, with the first level's temperature for the first layer, and a point below the first level was NaN. On two HRRR columns written as flag-5 files, `PRES` sampled at a height was up to 0.85 hPa and level heights 13.5 m off the compiled `prfsig`; they now agree within 0.007 hPa and 0.3 m. This changes `sample_points`, `z_agl()`, `z_msl()` and `WrfAxis.to_height_agl()`, whose ground temperature is now the first level's brought down adiabatically (#94)

- `concat()` writes its output to a hidden `.partial` file beside `dest` and renames it only when every input is in, as `extract_subset`, `write_dataset` and downloads do. An interrupted or failed run used to leave a short file under the final name, after truncating any earlier output there; now an earlier output stays as it was and no partial file is left behind

- `arlmet.__email__` is the address in the package metadata (`jameskmineau@gmail.com`)

- `pack` (and so `write_dataset`, `File` writes, and every crop or rewrite that unpacks) writes the record HYSPLIT's `pakout` writes: the same bytes, exponent, precision and initial value. It used to set values below the precision to zero before packing, so a small corner value was written as an initial value of 0; it gave a constant field exponent 0 where `pakout` gives 1; and it computed the exponent and the encoder loop in double precision, where `pakout` uses single, so near a power of 2 the exponent could differ (8192 got 14, `pakout` gives 13). Re-packing 29,908 records of six NOAA files, 2,243 (7.5 %) came out different from `pakout`'s; now none do. `pack` raises `ValueError` for NaN or infinite values instead of failing on them with an unclear error (#72)

- `unpack` (and so every read: `DataRecord.read()`, `open_dataset`, `extract_subset` with a crop, `sample_points`) gives the values HYSPLIT's `pakinp` gives, bit for bit. A value smaller than the record's precision is kept in the first column (`x = 0`), as `pakinp` keeps it, instead of being read as 0, and the first column is summed in single precision from the initial value, in `pakinp`'s order, so the last bits of many values change and a window's values equal the same cells of the full field (they could differ before). On 30,208 records of six NOAA files (GDAS, NAM12, NAMS Hawaii, Reanalysis, HRRR and an HRRR crop) every record now reads as the compiled `pakinp` reads it, for the full grid and for two windows, where 48 % did before; 8.4 % of the values change, 85 % of those by less than 10⁻⁴ of the record's precision and none by more than one precision (#60)

- Record headers write the precision and the initial value as Fortran's `E14.7` writes them (HYSPLIT's `pakrec`). A value exactly halfway at the seventh digit (9763.0625, 5301842.5) is rounded to even, as Fortran does, instead of up or down by double-precision division, so it reads back as the float32 HYSPLIT's writer would give; and a mantissa that rounds up to 1 is written `0.1000000E-03`, not `1.0000000E-04`. Of 200,099 float32 values, 1,667 used to be written differently from gfortran; now none are (#73)

- **Breaking:** lat/lon files that `extract_subset` or `write_dataset` rewrites keep their longitudes in the convention HYSPLIT reads. The index record's longitudes (`sync_lon`, `pole_lon`, `tangent_lon`) are read as stored, as HYSPLIT reads them, instead of wrapped to [-180, 180], so `Projection` and the `arl_grid` attributes hold, for example, `sync_lon = 235.0` for a file stored in 0-360 east; `calculate_coords` and the `lon` coordinate are unchanged. A crop, a crop of a crop, a levels-only copy and `write_dataset(open_dataset(...))` of a 0-360 file used to be written with `sync_lon = -125` and `pole_lon = -1`, which HYSPLIT's `gbl2xy` places 360 degrees away (HYSPLIT's `xtrct_grid` read values from outside the requested cells). A lat/lon crop is now written as `xtrct_grid` writes one: `sync_lon` in 0-360 east (a crop across 0 E from a grid that starts at 180 W: `sync_lon = 350`) and `pole_lat`/`pole_lon` its last cell. Projected files keep their stored longitudes too, so an uncropped copy of NOAA's HRRR, NAM, NAMS Alaska and Hawaii files has the source's projection text exactly (#82)

- Lambert conformal grids whose reference latitude (`tangent_lat`, the index record's third field) differs from the cone's tangent latitude (`cone_angle`) are placed as HYSPLIT places them: the grid spacing holds at the reference latitude, as in HYSPLIT's `stcm1p`, instead of at the cone's. WRF runs converted by HYSPLIT's `arw2arl` with two true latitudes are such grids; on a 27 km WRF file (reference latitude 25, cone 37.86) every lat/lon was up to 3.3 cells (89 km) off HYSPLIT's, and now agrees within 0.0001 cells. This changes `calculate_coords`, `fractional_indices`, the crop window of `extract_subset` and the points `sample_points` reads on those grids; grids with equal latitudes (NOAA's HRRR, NAM, NARR, NAMS) give the same coordinates as before, to the bit. A `cone_angle` of ±90 is always polar stereographic about that pole, as in HYSPLIT, whatever `pole_lat` says (it used to give an oblique stereographic projection when `pole_lat` was not ±90) (#79)

- Records flagged missing (a negative forecast hour in the record header, or the name `NULL`) read as NaN through `DataRecord.read()`, `open_dataset` and `sample_points`, and a missing `DIF*` record adds nothing to its parent, as HYSPLIT's `metinp` skips them; they used to be read as data (HYSPLIT's writer leaves spaces in a record it never fills, `pakini.f`). `File.check()` lists them, and says when a time step has more than the 20 at which HYSPLIT stops. A field that is NaN everywhere is written as a missing record, as `pakini.f` writes one (forecast hour -1, no values, checksum 0), so a cropped `extract_subset` keeps it missing; `write_dataset` still writes no record for an all-NaN slice (#84)

- **Breaking:** on sigma (flag 1) and hybrid (flag 4) files, level heights are found as HYSPLIT's `prfsig` and `prfecm` find them, so a value sampled at a height comes from the level HYSPLIT reads. A sigma level's pressure is the `PRES` field when the file has one (NOAA's HRRR, WRF output converted as flag 1), not the nominal `sigma * PRSS`, which on HRRR is up to about 55 hPa off aloft; each layer's thickness uses the virtual temperature `TEMP (1 + 0.61 q)`, with `q` from `SPHU`, else `RELH`; and the column starts at the ground, at `PRSS` and `T02M` (else `TMPS`, else the first level's `TEMP` brought down adiabatically). On two HRRR columns `PRES` sampled at a height read up to 39 hPa high at 1 to 4 km and 63 hPa above 4 km; it now agrees with HYSPLIT's compiled `prfsig` within 0.006 hPa. This changes `sample_points` (`z_kind="agl"`, `"msl"`, and `"pressure"`, which now uses `PRES`), `pressure()` (the `PRES` field on a sigma dataset that has it), `z_agl()` and `z_msl()`. Hybrid levels keep their nominal pressure, as in `prfecm`. `SigmaAxis.to_height_agl()` uses `pressure=` when given, and `hypsometric_z_agl()` takes `surface_temperature=` for the first layer (#66)

- On sigma and hybrid files `sample_points` treats level 0 as the ground, as HYSPLIT does: a point between the ground and the first level is interpolated from the ground values instead of being NaN (`PRSS` for `PRES`, the ground temperature for `TEMP`, `U10M` and `V10M` for `UWND` and `VWND`, zero for `WWND` and `DZDT`, the first level's value for any other variable), and pressure is interpolated as `ln p`, linear in height. HRRR's first level is 8 to 9 m above ground; in a 6 h STILT run 4 % of the particle positions were below it (#66)

- The virtual `"pressure"` variable of `sample_points` works on sigma and hybrid files: it was NaN at every height with `z_kind="agl"` or `"msl"`, and `z_kind="native"` raised `ValueError` because `PRSS` was not read (#64, #65)

- `DIF*` records are paired with their parent by HYSPLIT's name table, as HYSPLIT's reader pairs them, instead of with the record before them: `DIFW` corrects `WWND` or `DZDT`, `DIFT` corrects `TKEN` or `TKEU`, and at the surface any `DIF*` corrects `TPP*` or `PRT*`, in each case the nearest such record before it on its level. Files from NOAA's `era52arl`, which lists `DIFW` and `DIFR` last on each level, now read as HYSPLIT reads them: arl-met added the vertical-velocity correction to `RELH` and the precipitation correction to `USTR`, and none to `WWND` and `TPP1`. A rewrite, crop or uncropped `extract_subset` writes each DIF right after its parent (#62)

- A `DIF*` record that the name table pairs with nothing (another name above the surface, or no parent before it on its level) is applied to nothing, as HYSPLIT skips it, and opening the file raises one `ARLFormatWarning` that counts them and says where they are; a rewrite or subset leaves them out. A `DIF*` record that opens a level used to be paired with the last record of the level above, so reading that record failed with a header mismatch, and one that opens a time step raised `ARLFormatError` (#24, #62)

- `DataRecord.verify_checksum()` returned `False` for every record whose stored checksum is 0. A stored 0 means no checksum was recorded (HYSPLIT's writer leaves 0 for a record it did not pack, and its reader never compares checksums), so it now returns `True` for them. NOAA's GDAS, GFS and NAM12 files store 0 for the precipitation and fluxes taken from a 6-hour forecast at 00, 06, 12 and 18 UTC, so half of those records were reported as damaged. The *Checking Files* and *ARL File Format* guides now say how to check the values (#56)

- The concatenating guide, the `concat` module docstring and the README gave 12 as HYSPLIT's limit for a single grid. The 12 is the cap when the `CONTROL` file lists each met file as its own grid (one number); two numbers, `1 N`, give one grid with `N` files in time, up to 128 per grid. They now say so, and that joining files still helps a run of more than 128 files and tools that write the one-number form, such as STILT-R (#50)

## [0.1.0b3] - 2026-10-07

### Added

- `File.check()` lists what is wrong with a file that opens: a time step
  with fewer records than the first, time steps that are not evenly
  spaced, and data records whose header cannot be read or names another
  variable, level, or hour. Each would make HYSPLIT stop partway or read
  bad values (#47). Guide: *Checking Files*.
- The documentation has a version dropdown. The site opens at the latest
  release, `dev/` follows `main`, and each release keeps its own pages.

### Changed

- The version comes from git tags (setuptools-scm). Between releases,
  `arlmet.__version__` is a dev version such as `0.1.0b3.dev5+g1a2b3c4`
  instead of the last release's number.

## [0.1.0b2] - 2026-10-06

### Added

- `Archive.source`: the source id the headers of an archive's files carry
  (`"HRRR"`, `"NAM"`, `"GDAS"`, ...), so a caller can tell which product an
  archive holds without downloading a file (#42). GDAS 0.5° files before
  2013-07-29 carry `"GHDA"`, an earlier id of the same product.

### Removed

- The API stability policy page (`docs/stability.rst`). arl-met is in beta and its API may still change; the README's "Status" note says so, and breaking changes stay marked **Breaking** here

## [0.1.0b1] - 2026-09-30

### Added

- Support for Python 3.13 and 3.14: tested in CI and built as wheels for Linux, macOS, and Windows
- `arlmet.archives.ARCHIVES` (read-only mapping of every archive class by `name`) and `arlmet.archives.get_archive(name, **options)`, so an archive can be chosen by name, e.g. from a config file. Subclasses of `Archive` that set `name` are registered automatically, including ones defined outside arlmet
- API stability policy (`docs/stability.rst`): what counts as the public API that beta freezes, and how versions change from here. README's "Alpha status" section is now "Status and stability"
- `ARLFormatError` (subclass of `ValueError`, so existing `except ValueError` handlers still catch it) and `ARLFormatWarning`, new public exports. `ARLFormatError` is raised for malformed file content: unparseable record headers or index records, truncated files, inconsistent index records, and `DIF*` records without a parent. Messages name the file and byte position where known
- `GridWindow` is exported from `arlmet` (it appears in `DataRecord.read(window=)`, `Grid.window_from_bbox()`, `Grid.subset()`, and `Grid.full_window()`), and it and the `VerticalAxis` subclasses (`SigmaAxis`, `PressureAxis`, `TerrainAxis`, `HybridAxis`) are in the API reference
- Every public module defines `__all__`
- `File.add_record()` is documented and tested, and accepts `diff=` like `RecordSet.create_datarecord()`
- xarray backend: `xr.open_dataset(path, engine="arl")` opens ARL files, with the same `bbox`, `levels`, and `drop_variables` options as `arlmet.open_dataset()` plus xarray's own (e.g. `chunks=` for dask). ARL files are recognized by their first record, so `engine=` can usually be omitted (#22)

### Changed

- Wheels are built with cibuildwheel 4 and smoke-tested (the C packer must import and round-trip) before publishing. The wheel build also runs on pull requests that touch the build configuration, so a broken build is caught before a release is tagged
- Building from source needs setuptools >= 77 (for the SPDX `license` field)
- `CONTRIBUTING.md` setup steps now work: they used a `dev` extra that does not exist (it is a dependency group)
- **Breaking:** `Archive.fetch(..., dest_dir=)` (was `local_dir=`), matching the `dest`/`dest_dir` output naming used everywhere else; `Archive.paths_for_range()` (was `keys_for_range()`), since the paths are the same on every mirror, not just S3 keys
- **Breaking:** `concat_by_time(..., start=, end=)` replaces `time_range=(start, end)`, matching `Archive.fetch(start, end)`; either bound may be omitted to leave that side open
- **Breaking:** the download module is renamed for what it holds: each class is one dataset in NOAA's ARL archive (a filename convention and a start date), not a place to download from. `arlmet.sources` → `arlmet.archives`, `MeteorologySource` → `Archive`, and every product class `…Source` → `…Archive` (`HRRRSource` → `HRRRArchive`, `NAMSSource` → `NAMSArchive`, ...). `fetch(backend=)` → `fetch(mirror=)` (values unchanged: `"s3"`, `"ftp"`, `"http"`), since "backend" also names xarray's I/O engines. The install extra is `arlmet[archives]` (was `arlmet[sources]`). The `name` strings (`"hrrr"`, `"nam12"`, `"gdas1"`, ...) and cached file names are unchanged, and "source" now means only the ARL source ID
- **Breaking:** `File.create_grid(nx, ny, *, pole_lat, pole_lon, ...)`: the 11 projection parameters are keyword-only, so they cannot be silently transposed (e.g. `tangent_lat`/`tangent_lon`)
- The Code Quality workflow builds the docs with Sphinx warnings as errors, so broken docstrings and cross-references fail CI on pull requests
- **Breaking:** one path-parameter scheme across the file operations: inputs are `path` / `paths`, outputs are `dest` (a file) / `dest_dir` (a directory). `source` now means only the 4-character ARL source ID (`File.source`, `ds.attrs["source"]`) and the `arlmet.archives` module. The renames are `extract_subset(source_path, destination_path, ...)` → `extract_subset(path, dest, *, bbox, levels, variables)`, `File.extract_subset(destination_path, ...)` → `File.extract_subset(dest, *, ...)`, `concat(sources, destination, *, sort)` → `concat(paths, dest, *, sort)`, `concat_by_time(directory, output_directory, ...)` → `concat_by_time(directory, dest_dir, *, ...)`, and `sample_points(source, points, variables, ...)` → `sample_points(files, points, variables, *, ...)`. Positional calls are unaffected except for `concat_by_time`'s `freq`. `open_dataset`/`write_dataset` keep xarray's `filename_or_obj`
- **Breaking:** `concat_by_time()`'s `freq` is now keyword-only: `concat_by_time(directory, dest_dir, freq="1D")`
- **Breaking:** `extract_subset()`, `File.extract_subset()`, and `concat()` return the output path (`pathlib.Path(dest)`) instead of the new file opened in read mode, so nothing holds a file handle after the call. Drop any `.close()` or `with` on the result and open the path with `File(...)` or `open_dataset(...)` when you need its contents
- **Breaking:** `sample_points()` and `File.sample_points()` return a copy of `points` with every column and the index preserved, plus one column per sampled variable, as their docstrings said. Previously only `lon`/`lat`/`z`/`time` were kept (as floats and Timestamps, with a `time` column added when it came from `time=` or the file). A variable name that matches an existing column now raises `ValueError` instead of overwriting it
- **Breaking:** `sample_points(..., time=...)` with a `time` column in `points` now raises `ValueError` as ambiguous; previously `time=` was silently ignored despite being documented as an override. With no `time` column and no `time=`, the single valid time of the input file(s) is used, and inputs with more than one time raise `ValueError` (this now also applies to a sequence of files that together hold one time)
- `z_kind` and `method` of `sample_points()` and `File.sample_points()` are typed as `Literal["native", "pressure", "agl", "msl"]` and `Literal["linear", "nearest"]`, and invalid values raise `ValueError` before any file is read. `File.sample_points()` documents each `z_kind` in full, including the fields each vertical coordinate system needs
- `extract_subset()` and `write_dataset()` write to a temporary file next to the output and rename it into place when complete, so an interrupted run never leaves a truncated file under the final name (which a later run could mistake for a finished output, e.g. a cached crop)
- `write_dataset()` renumbers upper-air levels `1..N` in `level` coordinate order, so a Dataset holding a subset of a file's levels (from `open_dataset(levels=...)` or `ds.sel(level=...)`) is written as a compact file, as `extract_subset()` does. An explicit `vertical_axis=` must have one level per `level` coordinate value plus the surface
- `open_dataset()` records the input path in `ds.encoding["source"]`, as xarray's own backends do
- **Breaking:** options are keyword-only: `open_dataset(path, *, drop_variables=, bbox=, levels=)`, `File(path, mode="r", *, source=, grid=, vertical_axis=)`, `RecordSet.create_datarecord(variable, level, *, forecast, data=None, diff=None)`, `File.add_record(time, variable, level, *, forecast, data=None, diff=None)` (`level` is now positional-or-keyword, `forecast` is required), and `DataRecord.to_xarray(*, squeeze=True)`. `open_dataset(levels=)` and `File.to_dataset(levels=)` accept any iterable of ints
- **Breaking:** `VerticalAxis.to_pressure()` and `to_height_agl()` take explicit keyword-only inputs instead of `**kwargs`: `to_pressure(*, surface_pressure=None)` and `to_height_agl(*, surface_pressure=None, temperature=None, hgts=None, terrain=None)`. Each axis uses only the inputs it needs; a missing one raises `ValueError` naming it instead of a bare `KeyError: 'surface_pressure'`
- **Breaking:** `Projection`, `Grid`, `Header`, and `IndexRecord` are frozen dataclasses, and `VerticalAxis` attributes cannot be reassigned (`FrozenInstanceError`); `VerticalAxis.levels` is a read-only array (no longer a copy per access). Mutating a `Projection` or `Grid` used to leave its cached CRS stale. Use `dataclasses.replace()` or build a new axis. `Grid.crs`/`Grid.origin` are cached properties, and `Projection.params` is computed on access (a new dict each time) instead of being a dataclass field
- **Breaking:** `Grid.calculate_coords()` returns `name -> (dims, values)` for every grid (lat/lon grids used to return bare arrays, projected grids tuples), ready for `xr.Dataset(coords=...)`
- **Breaking:** `IndexRecord.nx`/`ny` are the full grid size (they were the remainder below 1000, with the real size in `total_nx`/`total_ny`); the remainder is derived when serializing, and a `header.grid` that does not match raises `ValueError`. `IndexRecord.index_length` is a computed property, so `tobytes()` no longer mutates the record
- **Breaking:** `unpack()` returns `numpy.ndarray[float32]` and its `window` argument is keyword-only; the six leading arguments stay positional
- **Breaking:** `File[int]`, `iter(File)`, and `File.records` follow the sorted `File.times` instead of on-disk order
- `(level, variable) in recordset` now works like `recordset[(level, variable)]` (it was always `False`); `"TEMP" in recordset` still means the variable exists at any level. `File.__contains__` returns `False` only for keys that are not timestamps instead of swallowing every exception
- `NAMSArchive(domain=)` is typed `Literal["conus", "ak", "hi"]` and `Archive.fetch(mirror=)` `Literal["s3", "ftp", "http"]`; `File.__enter__` returns `Self`; `ds.arl.grid`/`ds.arl.vertical_axis` and `DataRecord.__getitem__` have return types
- `extract_subset()` without a horizontal crop (no `bbox`, or a `bbox` covering the whole grid) copies the selected records byte for byte, rewriting only their header level numbers and the index records, instead of unpacking and re-packing every record. Keeping 5 of 27 levels of a 614x428 NAM12 file (8 times) drops from 3.3 s to 0.27 s (~12x), and 5 of 18 levels of a 73x144 global reanalysis file (124 times) from 1.5 s to 0.3 s (~5x). Output values are now exactly the input's: re-packing re-quantized records written by other tools (e.g. NOAA's) and their `DIF*` corrections, shifting values by up to a few packing-precision units. For arlmet-written files without `DIF*` records the output is byte-identical to before. Memory is now a few records instead of one time step (#28)

### Removed

- **Breaking:** Python 3.10 support. arlmet now requires Python 3.11 or newer (3.10 reaches end-of-life in October 2026, and current NumPy no longer supports it)
- **Breaking:** `unpack(driver=)` (only NumPy was ever used) and the dead `DataRecord._load_from_disk()`
- **Breaking:** `Grid.coords` (a duplicate of `Grid.calculate_coords()`), `VerticalAxis.calculate_coords()` (a duplicate of `.levels`), `IndexRecord.total_nx`/`total_ny` (now `nx`/`ny`), and `Header.__getitem__` (use attributes)
- **Breaking:** internal helpers are private: `File.register_diff_binding()` → `_register_diff_binding()`, and `IndexRecord.parse_fixed()`/`parse_extended()`/`serialize_fixed()`/`serialize_extended()` → underscored
- `File.add_record()` no longer special-cases empty or all-NaN `data` (it set `forecast=-1`, but such a record then failed when the time step was flushed); `forecast` is always required

### Fixed

- Reading records of one `File` from several threads, e.g. dask chunks from `open_dataset(...).chunk()`, could return another record's data or raise `ARLFormatError: DataRecord header mismatch`. All reads share one file handle, and one thread's seek could land between another thread's seek and read. Record reads are now serialized per `File`
- Package data listed `resources/*`, a directory that is not in the repository, so wheels built from a local checkout that had it shipped files that release wheels did not. Only `py.typed` is package data now
- `sample_points()` returned NaN for every point more than 180° east of a lat/lon grid's origin, so on global grids starting at 0°E (GDAS, GFS, Reanalysis) the whole western hemisphere, all of the Americas, sampled as NaN, whether given as `-90` or `270`. Longitudes are now measured eastward from the origin in [0, 360), and on grids spanning all 360° points between the last and first columns interpolate across the seam. New `Grid.wraps_lon` property
- `extract_subset(p, p)` and `write_dataset(open_dataset(p), p)` truncated the input file before reading it, destroying it on multi-time files. Both now raise `ValueError` when the output is the input (including through a symlink or hard link)
- `open_dataset()` followed by `write_dataset()` failed on files with a variable stored on only some levels: `open_dataset()` fills those levels with NaN (its docstring wrongly said it never NaN-pads), and `write_dataset()` rejected any NaN. An all-NaN slice is now written as no record; a partly-NaN slice still raises
- `open_dataset(levels=[0, 2])` (and `ds.sel(level=...)`) rebuilt the vertical axis with 0.0 filled in for every level left out, so `ds.arl.vertical_axis` was wrong (`[0, 0, 2000]`) and `write_dataset()` wrote bogus levels. The axis is now the surface plus the Dataset's levels (`[0, 2000]`)
- README and the writing guide built a vertical axis with `arlmet.VerticalAxis(flag=2, ...)`, which raises `TypeError` since `VerticalAxis` became abstract; they now use `arlmet.PressureAxis(...)`
- `Archive.fetch(..., bbox=...)` / `levels=` staged the full uncropped download in the system temp directory (~3 GB per HRRR file), which could fill small `/tmp` partitions, and `extract_subset` wrote the crop directly under the cached name, so an interrupted fetch left a truncated file that later calls reused as a cache hit. The download and the crop are now both staged as hidden `.<name>.<random>.partial` files in `dest_dir`, the crop is moved into place with `os.replace` only once complete, and both temp files are removed on success or failure
- Plain (uncropped) downloads used a fixed `<name>.tmp` temp path, so concurrent fetches of the same file (e.g. parallel SLURM jobs) wrote to the same temp file. Each download now gets its own unique hidden `.partial` file, moved into place with `os.replace`
- Cached file names rounded the bbox to two decimals, so bboxes differing only in the third decimal shared a cache file and `fetch` returned the wrong crop. Values with more than two decimals are now kept in full (`.crop_-111.925_...`); bboxes with at most two decimals keep exactly the same name as before (`.crop_-112.00_40.25_...`), so existing caches still match
- `start_date` was declared on every archive but never checked, so a range before the archive began produced keys for files that don't exist and failed at download time. `paths_for_range()` and `fetch()` now raise `ValueError` if the range begins before the source's `start_date`
- Opening a corrupt or non-ARL file raised a bare `ValueError: invalid literal for int() ...` from deep inside the header parser. It now raises `ARLFormatError` naming the file, byte position, and the field that could not be parsed
- A truncated file opened without error and only failed later, on read. `File` now raises `ARLFormatError` when the file size is not a whole number of records or when an index record declares more data records than remain in the file
- Files that repeat a whole time step (index record and data records), as some NOAA HRRR archive files do, could not be opened: `ValueError: A RecordSet for time ... already exists`. A byte-identical repeat is now skipped with an `ARLFormatWarning`, so the file opens with each time once and rewriting it (e.g. `extract_subset()`) drops the repeat; a repeat with different content raises `ARLFormatError` (#16)
- Reading an index record wrapped every one of the 12 projection fields above 180 by -360, so e.g. a projected grid with `sync_x = 900.5` (a grid index) read back as `540.5`. Only the longitude fields (`pole_lon`, `tangent_lon`, `sync_lon`) are wrapped now
- `concat_by_time()` put a file whose valid times crossed a `freq` bin boundary wholly into its first bin, so e.g. a file spanning 18Z–00Z landed in the earlier day's output. It now raises `ValueError` naming the file (files are never split) (#26)
- `concat_by_time()` silently overwrote output files when `template` gave two bins the same name (e.g. `"{time:%Y%m%d}"` with `freq="6h"`). It now raises `ValueError` before writing anything
- `sample_points()` on a single file raised a bare `KeyError(Timestamp(...))` for a point time not in the file, while a sequence of files raised a descriptive `ValueError`. Both now raise the same `ValueError` naming the missing times and the time range the input file(s) cover. A `NaT` point time now raises `ValueError` instead of silently giving NaN
- The private `_sample_points_from_file` docstring described an HGTS-first/hypsometric fallback for `z_kind="agl"`/`"msl"` that the code does not do (and AGENTS.md invariant #10 forbids); it now documents the one method per vertical coordinate system that the code uses
- `extract_subset()`'s early check that a cropped grid can hold the index record ignored `DIF*` records, so a crop just big enough without them passed the check and then failed mid-write with a less helpful `ValueError`. The check now counts them and names the minimum bbox size

## [0.1.0a9] - 2026-09-29

### Added

- `MeteorologySource.fetch(..., levels=...)`: keep only the given vertical levels of each downloaded file, with or without `bbox`. The levels are part of the cached file's name (`.levels_0-19`), so files cropped to different levels are cached separately

## [0.1.0a8] - 2026-09-22

### Added

- `sample_points(..., earth_relative=True)` (also on `File.sample_points`): rotate sampled `UWND`/`VWND` and `U10M`/`V10M` from grid-relative to east/north using the meridian convergence of the file's grid, so sampled winds can be compared with observations. Winds in ARL files on projected grids are stored grid-relative, as HYSPLIT expects. Both components of a pair must be requested; lat/lon grids are unaffected
- `Grid.meridian_convergence(lon, lat)` and `Grid.rotate_winds(u, v, lon, lat)`: the angle from grid north to true north, and the rotation itself, for any projected grid. On the HRRR grid this reproduces the rotation in NOAA's HRRR FAQ (`0.622515 * (lon + 97.5)` degrees)

## [0.1.0a7] - 2026-09-22

### Added

- Zenodo citation metadata (`CITATION.cff`, `.zenodo.json`) so releases are archived on Zenodo and mint a citable DOI

## [0.1.0a6] - 2026-09-21

### Added

- `File.flush()`: write pending record sets to disk and release their in-memory data. When writing many time steps with the low-level `File` API, call it after filling each one so memory stays bounded by a single time step

### Changed

- `DataRecord.read()` no longer caches the full field on the record: each call reads from disk and returns a new array. Use `DataRecord.data` for a cached copy. Lazy `open_dataset()` Datasets therefore re-read from disk on each access, like other xarray backends; call `.load()` to keep the data in memory
- `extract_subset()` and `concat()` docs no longer say the returned `File` may be ignored; close it (`extract_subset(...).close()`) if you only need the file on disk, since an unclosed `File` keeps its file handle open until it is garbage collected
- Development tooling: the pre-commit ruff hook now matches the ruff pinned in `uv.lock` (0.15.10), so `ruff format --check` and the hook agree; docstring coverage is back to 100% (the Code Quality workflow requires 95%)

### Fixed

- Writers held every record in memory until the file was closed, keeping float32, packed, and byte copies of each field (~6x the output size). Worse, `File`, `RecordSet`, and `DataRecord` reference each other, so those buffers outlived the call until Python's cycle collector ran, and memory piled up across repeated calls (e.g. `extract_subset()` in a loop). Records now drop their buffers once written, and `extract_subset()` and `write_dataset()` write one time step at a time. Peak memory for a 12-time-step `extract_subset()` fell from ~6x to ~0.6x the output size, and memory still held after it returns fell from ~6x to ~0.05x
- Closing a write-mode `File` twice truncated the written file to 0 bytes: the second close reopened it with mode `"wb"`. Writers now reopen in append mode
- A `File` whose handle was closed by xarray's global file cache (which keeps at most `file_cache_maxsize`, default 128, files open) raised `ValueError: seek of closed file` on the next read or write. The handle is now reopened when needed
- Reading a lazy `open_dataset()` Dataset (opened without `bbox`) cached every full field it touched on the source records, plus a second copy for each DIF record, so it gradually held the whole file in memory. `write_dataset(open_dataset(path), ...)` peaked at ~5x the output size; it now peaks at ~0.6x

## [0.1.0a5] - 2026-06-19

### Added

- `concat(sources, destination, *, sort=True)`: concatenate multiple ARL files into one via a byte-level append. Inputs are first scanned to ensure they share a grid and vertical axis and do not repeat valid times, then joined in valid-time order (`sort=True`, the default) or in the order given. New public export `arlmet.concat`
- `concat_by_time(directory, output_directory, freq="1D", *, pattern, time_range, template, sort)`: batch form of `concat` that groups a directory of ARL files into time-binned chunks — e.g. 6-hourly HRRR files into daily files. Each file is assigned to a bin by its first valid time, read from the index record rather than parsed from the filename. New public export `arlmet.concat_by_time`

### Changed

- Internal layout: the file operations now live under an `arlmet.ops` subpackage. `arlmet.subset` → `arlmet.ops.subset`, `arlmet.sampling` → `arlmet.ops.sample` (module renamed for consistency with `concat`/`subset`), and `arlmet.concat` → `arlmet.ops.concat`. The public top-level API is unchanged — `arlmet.extract_subset`, `arlmet.sample_points`, `arlmet.concat`, and `arlmet.concat_by_time` all still import from `arlmet` directly. Only code importing the submodules by path is affected

## [0.1.0a4] - 2026-06-03

### Added

- `sample_points()` now accepts paths in addition to open `File` objects, for a single source or a sequence (mix of paths and files allowed). Paths are opened in read mode and closed automatically; caller-opened files are left open. This removes the need for the caller to manage file lifecycles (e.g. `contextlib.ExitStack`) when sampling across multiple files
- `File.extract_subset(destination, ...)` method, mirroring the module-level `extract_subset()` for callers that already hold an open file
- `arlmet.vertical.hypsometric_z_agl()`: a pure-NumPy hypsometric height helper, usable without xarray. The xarray `z_agl()` helper and point sampling now share this single implementation
- User guides for point sampling (`docs/sampling.rst`) and vertical coordinates (`docs/vertical.rst`); the vertical helpers `pressure()`, `z_agl()`, and `z_msl()` are now listed in the API reference
- Polymorphic `VerticalAxis` subclasses: `SigmaAxis`, `PressureAxis`, `TerrainAxis`, `HybridAxis`. Each subclass owns its `to_pressure()` and `to_height_agl()` methods, mirroring HYSPLIT's `prfcom` flag dispatcher. Construct via `VerticalAxis.from_flag(flag, levels, offset=)` or use a subclass directly
- New public exports: `arlmet.SigmaAxis`, `arlmet.PressureAxis`, `arlmet.TerrainAxis`, `arlmet.HybridAxis`

### Changed

- `sample_points(source, ...)`: `source` may now be a path, an open `File`, or a sequence of either (previously a single `File` or sequence of `File`)
- `extract_subset()` now returns the newly written subset opened as a read-mode `File` (previously returned `None`), so it can be chained into analysis (`with extract_subset(...) as sub: ...`). Callers that only need the file on disk can ignore the return value
- **`VerticalAxis` is now an abstract base class.** Direct `VerticalAxis(flag=..., levels=...)` construction no longer works; use `VerticalAxis.from_flag(...)` or a subclass constructor
- Vertical coordinate dispatch in `pressure()`, `z_agl()`, `z_msl()`, and `sample_points()` now delegates to subclass methods instead of if/elif flag chains
- `z_agl()` for pressure-level (flag=2) files now requires `HGTS` in the dataset, matching HYSPLIT `PRFPRS`. The previous hypsometric fallback for flag=2 files without HGTS has been removed
- `z_agl()` for sigma/hybrid (flag=1/4) files now always uses hypsometric integration from `PRSS` and `TEMP`, matching HYSPLIT `PRFSIG`/`PRFECM`. These files never contain `HGTS` in practice

### Removed

- `VerticalAxis.sigma_to_pressure()` — replaced by `SigmaAxis.to_pressure()` and `HybridAxis.to_pressure()`
- `VerticalAxis.FLAGS` dict and `VerticalAxis.coord_system` property — `coord_system` is now a class attribute on each subclass
- Public `arlmet.sampling.sample_points_from_file`; single-file sampling is covered by `File.sample_points()` (method) and `sample_points()` (module function). The internal workhorse is now the private `_sample_points_from_file`

## [0.1.0a3] - 2026-06-01

### Added

- `typing_extensions>=4.0` as a runtime dependency; `override` is now imported directly instead of via a `TYPE_CHECKING` shim in each module
- Module-level docstrings and missing function docstrings across `collection.py`, `recordset.py`, `xarray/_accessor.py`, `xarray/_backend.py`, `xarray/_coords.py`, `xarray/_vertical.py`, and `xarray/dataset.py`; docstring coverage is now 100%
- `__repr__` on `Projection`, `Grid`, `VerticalAxis`, `DataRecord`, `RecordSet`, `File`, and `VariableView` — compact, informative string representations for all core classes
- `VerticalAxis.__len__`: `len(vaxis)` returns the number of levels
- `RecordSet.__contains__`: `"UWND" in rs` tests variable membership by name
- `File.__contains__`: `pd.Timestamp(...) in f` tests whether a time step is present
- `VariableView._lazy_shape`: infers `(time, level, ny, nx)` shape from record metadata without loading data
- pyrefly pre-commit hook (`facebook/pyrefly-pre-commit`) for static type checking

### Changed

- `__version__` simplified to `importlib.metadata.version("arlmet")`; the pyproject.toml fallback path has been removed
- Type checker switched from pyright to pyrefly (`preset = "strict"`); typing improved across all source modules

### Fixed

- `extract_subset()` copied diff (`DIF*`) records verbatim while repacking the parent with a new exponent and initial value tuned to the cropped window, leaving the diff aligned to the old quantization grid. This produced a small systematic value offset across the cropped subset (~3% of packing precision) that compounded in downstream STILT integrations. Diff records are now recomputed against the newly packed parent via `create_datarecord(diff=...)`, matching reference HYSPLIT behavior (#15, closes #14)

## [0.1.0a2] - 2026-05-13

### Added

- C extension `_pack` (`_pack.c`) implementing the ARL feedback-loop differential encoder; replaces the pure-Python inner loop in `pack()`
- `TestPackCore` tests validating the C extension byte-for-byte against a Python reference implementation across gradient, signed-value, and running-reconstructed-value cases
- `test_file_copy_is_byte_identical` end-to-end test: writes a synthetic ARL file, reads every record, rewrites to a copy, and asserts binary equality

### Changed

- `pack()` delegates the inner feedback loop to the C extension; `numba` dependency removed
- `setup.py` added alongside `pyproject.toml` to declare the C extension with a dynamic `numpy.get_include()` path
- `pyproject.toml` build-system now requires `numpy>=1.24` so the C extension can be compiled at install time

### Removed

- `numba` dependency and JIT-compiled `_pack_core` — eliminated ~1.4 s per-process warm-up with no change to correctness

### Fixed

- Codecov uploads not running: replaced `!always()` condition with `!cancelled()`
- Coverage XML not generated: added `--cov-report=xml` to pytest command
- Coverage upload missing explicit `files: coverage.xml`
- Test results upload switched from `codecov/test-results-action@v1` to `codecov/codecov-action@v5` with `report_type: test_results` and explicit `files: junit.xml`

## [0.1.0a1] - 2026-05-11

Initial public alpha of `arl-met`, providing the current core package surface for
reading, writing, subsetting, and sampling NOAA ARL meteorology files.

- low-level ARL file reading and writing through `File`, `RecordSet`, and `DataRecord`
- xarray Dataset read/write support for the common flat ARL Dataset contract
- direct subset extraction through `extract_subset()`
- point sampling through `sample_points()`
- NOAA source helpers for common ARL archives
- vertical helper functions `pressure()`, `z_agl()`, and `z_msl()`
- parent-led `DIF*` generation for low-level writes and `write_dataset()`
- switched package versioning to PEP 440 semver-style alpha releases
- tightened dependency metadata with explicit minimum version pins
- `write_dataset()` intentionally targets the common-case Dataset contract
- complex multi-record DIFF chains are not yet tested
- WRF vertical flag 5 is not implemented
