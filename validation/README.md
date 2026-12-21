# Validation against HYSPLIT

The numbers in `docs/reference/hysplit.rst` that say arl-met agrees with HYSPLIT
(`prfsig`, `prfprs`, `prfecm`, `metlvl`, `zindex`, `adv3nt`, the 11-file table) come from the programs in this folder. They are run by hand, like the slow test;
CI does not run them. `converters/` is different: it holds stored files that the normal
test run reads (`converters/README.md`).

## How it works

HYSPLIT is Fortran, and its routines cannot be called from Python. Each *driver* in `fortran/`
is a short Fortran program linked against HYSPLIT's own `libhysplit.a`: it reads an ARL file,
calls the HYSPLIT routines, and prints their results. The `compare.py` scripts run arl-met on
the same inputs and compare.

| Driver | Calls | Used by |
|---|---|---|
| `fortran/hyrun.f90` | `METLVL`, `PRFSIG`/`PRFPRS`/`PRFECM` on HYSPLIT's internal levels, `ZINDEX`, `ADV3NT`, and `hymodelc`'s `PARTICLE_STILT.DAT` interpolation | `sampling/` |
| `fortran/hyorder.f90` | the same profile routines at the point's own height above each grid point (the order of operations without `model_top`) | `sampling/` |
| `fortran/hyref.f90` | `METINI`/`METSET`, `PAKINP`, the map routines, and the profile routines on real columns | `files/` |

## Layout

```
validation/
  build.sh              builds the three drivers and xtrct_grid into build/ (not tracked)
  fortran/              hyrun.f90, hyorder.f90, hyref.f90
  sampling/             sample_points at heights against HYSPLIT's internal levels
    files.tsv             the 11 met files (product, file name)
    compare.py            one file -> one JSON; reads HYSPLIT's values from hysplit/ if there
    run.sh                every file in files.tsv
    summarize.py          prints the JSON as the docs table
    hysplit/              HYSPLIT's values, one .npz per file (the Fortran output, float32)
    results/              one JSON per file
  files/                labels, grid, values and profile columns of real files against hyref
    files.tsv             the met files (product, file name)
    compare.py, run.sh, summarize.py
    results/              one JSON per file
  subset/               extract_subset against HYSPLIT's xtrct_grid (tests/test_subset_slow.py's cases)
    compare.py            one case and its downloaded file -> one JSON (the test's own checks)
    summarize.py          prints the JSON as tables
    results/              hrrr.json, gdas1.json
  converters/           a converter's input and the file HYSPLIT's data2arl program wrote from it
    era52arl/             ERA5 on pressure levels: tests/test_data2arl.py compares from_era5 with it
    api2arl-era5/         ERA5 on model levels
    api2arl-gfs/          GFS
```

## Running

The met files are not in the repository. `files.tsv` gives each file's name and product; put
the files in one folder (`DATA_DIR`) under those names. NOAA's archive (`arlmet.archives`)
serves GDAS 1° and 0.5°, GFS 0.25°, NAM 12 km, NAMS, HRRR and HRRR v1. The WRF files
(`wrfout_*`) are the Lin group's own `wrf2arl` output, and the `crop` files are `extract_subset`
crops of HRRR; neither can be downloaded.

Compare arl-met with the stored HYSPLIT values (no HYSPLIT needed; run it in a job):

```bash
DATA_DIR=/folder/with/the/met/files validation/sampling/run.sh /tmp/out validation/sampling/hysplit
python validation/sampling/summarize.py /tmp/out
```

Run HYSPLIT again (needs a HYSPLIT library you built, and `gfortran`):

```bash
HYSPLIT_LIB=/path/to/hysplit/library validation/build.sh
DATA_DIR=... validation/sampling/run.sh /tmp/out /tmp/hysplit-values
DATA_DIR=... validation/files/run.sh /tmp/files-out
```

The points are fixed (numpy seed 29 in `sampling/`, seeds 0 to 2 in `files/`), so a run
gives the same points every time. `files/` always needs the drivers: it checks bytes and
decoded fields too, and stores no HYSPLIT values.

## HYSPLIT version

The drivers were linked against `libhysplit.a` built from HYSPLIT **v5.3.2** (the `v5.3.2`
commit of the Lin group's HYSPLIT checkout; later commits there change `advpnt.f`,
`emspnt.f` and `hymodelc.F`, none of which a driver calls). No CHPC module is used.
The stored values in `sampling/hysplit/` are from that build. `metlvl.f`'s pressure-to-height table
changed in 5.4.0 (`ZPH1(9)` 9.88 to 8.88), which alters the internal grid only for model tops below
about 1.1 km, and arl-met follows the newer table. The 2026-11-26 check of those tops used a
library built from **v5.4.2**: `build.sh`, then `sampling/compare.py --zdata TOP` on HRRR (sigma),
NAM 12 km and GDAS 1° (pressure) for tops of 300, 600, 800, 1100, 1200 and 25000 m (40 random
points and 20 nodes each). Every grid agrees in level count and in height to 0.001 m (HRRR with a
300 m top: 11 levels from 5 m; NAM and GDAS with 600, 800 and 1100 m: 7, 8 and 9 levels), and the
sampled values to 0.001 K and m/s and 0.005 hPa on HRRR, less on the others.
The run's own grid is in its `MESSAGE` file (`Internal grid parameters (nlvl,aa,bb,cc)`), which
`sample_points(internal_grid=...)` takes; a v5.4.2 `hyts_std` run on the HRRR file with a 300 m top
printed `11 2.5 2.5 0.0` and sampling with that grid gives the same values as above.
`build.sh` also builds HYSPLIT's `xtrct_grid` from the same checkout; `tests/test_subset_slow.py`
compares `extract_subset` with it (set `ARLMET_XTRCT_GRID` to use another binary), so that test
is skipped, in CI too, where `validation/build/xtrct_grid` does not exist.

## Crops against xtrct_grid

`tests/test_subset_slow.py` crops two NOAA files with HYSPLIT's `xtrct_grid` and with
`extract_subset` and checks that arl-met's crop is no further from the source than
`xtrct_grid`'s, plus one packing step. It downloads the files (3.4 GB of HRRR), so run it in a
job, with `validation/build/xtrct_grid` built:

```bash
pytest tests/test_subset_slow.py -m slow -v --basetemp=/scratch/somewhere
```

The test only passes or fails. To record the numbers, run `subset/compare.py` on the files it
downloaded (pytest keeps them under `--basetemp`):

```bash
python validation/subset/compare.py hrrr  /scratch/somewhere/test_extract_subset_matches_xt0/20240718_00-05_hrrr validation/subset/results/hrrr.json
python validation/subset/compare.py gdas1 /scratch/somewhere/test_extract_subset_matches_xt1/gdas1.jul24.w3 validation/subset/results/gdas1.json
python validation/subset/summarize.py
```

Run 2026-11-11 with `xtrct_grid` from HYSPLIT v5.3.2 (`source/xtrct_grid.f` is the same at the
checkout's later commits) and arl-met at `464cdceb` (`main`); both test cases passed:

- **GDAS1** (lat/lon, `gdas1.jul24.w3`, 2024-07-18 00 UTC, western North America, 56 x 41
  cells, 18 levels): the two crops are identical, value for value. Each differs from the source
  by the re-packing of the smaller field, within one packing step but for `VWND` (0.40 m/s
  against a step of 0.25), which both tools give alike.
- **HRRR** (Lambert conformal, `20240718_00-05_hrrr`, 03 UTC, the Salt Lake Valley box):
  `xtrct_grid` keeps 113 x 77 cells, `extract_subset` 113 x 109, which hold them (see
  `docs/guides/cropping.rst`). On `xtrct_grid`'s cells the two crops differ by less than one packing
  step in every variable (largest: `V10M` and `VWND` 0.0625 m/s against a step of 0.063,
  `LHTF` 2 W/m² against 4, `SHTF` 1 W/m² against 2), because each re-packs a different window.
- **Time** (one run, files on VAST): HRRR 68.1 s for `xtrct_grid`, 1.9 s for
  `extract_subset`; GDAS1 12.2 s and 2.3 s.

## Stored results

`sampling/results/` and `files/results/` are the JSON that `compare.py` wrote on
2026-11-10 with arl-met at `dc305733` (`main`). They are the numbers the docs quote, and a rerun
on a later arl-met overwrites them. `sampling/hysplit/` holds HYSPLIT's side, so a change to
arl-met can be compared with HYSPLIT without rebuilding anything.
