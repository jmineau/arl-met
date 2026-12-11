"""
Converters against the ARL file HYSPLIT's own data2arl program wrote from the same input.

The input and HYSPLIT's file are in ``validation/converters``; its README says
how they were made.
"""

from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr

import arlmet
from arlmet.converters import from_era5, from_gfs

CONVERTERS = Path(__file__).parent.parent / "validation" / "converters"
ERA5 = CONVERTERS / "era52arl"
ERA5_MODEL_LEVELS = CONVERTERS / "api2arl-era5"
GFS = CONVERTERS / "api2arl-gfs"

# Names a reference program writes for a field arlmet names otherwise: era52arl's
# LTHF is LHTF, and api2arl_v6 labels a GFS bucket that is not one hour TPPT
# (an ARL name HYSPLIT does not read as rain), not TPP6.
REFERENCE_NAMES = {"LTHF": "LHTF", "TPPT": "TPP6"}

# What era52arl writes differently from from_era5 (the reasons are in
# arlmet.converters' docstring), undone on era52arl's values, and how many
# packing steps apart the two files' values may then be. The files agree to one
# step where both packed the same float32 value. The six below also differ by
# the input rounding of the GRIB download, so they get three.
ERA52ARL_DIFFERENCES = {
    "HGTS": (lambda x: x / 0.102 / 9.80665, 3),  # geopotential x 0.102, not / g
    "SHGT": (lambda x: x / 0.102 / 9.80665, 3),
    "TCLD": (lambda x: x * 100.0, 3),  # a fraction; HYSPLIT reads percent
    # J m-2 x 0.00028, not / 3600, and the fluxes with ECMWF's downward sign
    "SHTF": (lambda x: -x / 0.00028 / 3600.0, 3),
    "LHTF": (lambda x: -x / 0.00028 / 3600.0, 3),
    "DSWF": (lambda x: x / 0.00028 / 3600.0, 3),
}

# What api2arl writes differently from from_era5 on model levels, undone on
# api2arl's values. Both files are made from the same GRIB values, so the other
# fields agree to one step. These three are packed from different values, each
# within its own packing of the input, so they get two.
API2ARL_ERA5_DIFFERENCES = {
    "SHGT": (lambda x: x / 0.1 / 9.80665, 2),  # geopotential x 0.1, not / g
    "TCLD": (lambda x: x * 100.0, 2),  # a fraction; HYSPLIT reads percent
    # No DIFW record, which holds what packing WWND loses.
    "WWND": (lambda x: x, 2),
}


def packing_steps(path, name, var):
    """The precision each record of ``var`` was packed to, shaped to broadcast against it."""
    with arlmet.File(path) as f:
        precision = {
            (
                i,
                REFERENCE_NAMES.get(r.variable, r.variable),
                r.level,
            ): r.header.precision
            for i, t in enumerate(f.times)
            for r in f[t].records
        }
    levels = var["level"].values if "level" in var.dims else [0]
    steps = np.array(
        [
            [precision[i, name, level] for level in levels]
            for i in range(var.sizes["time"])
        ]
    )[..., None, None]
    return steps if "level" in var.dims else steps[:, 0]


def records(path):
    """The first time step's records as (variable, level, its DIF records), in arlmet's names."""
    with arlmet.File(path) as f:
        return {
            (
                REFERENCE_NAMES.get(r.variable, r.variable),
                r.level,
                *(d.variable for d in r.diffs),
            )
            for r in f[f.times[0]].records
        }


def assert_same_grid_levels_and_times(ours_path, ref_path):
    with arlmet.File(ours_path) as ours, arlmet.File(ref_path) as ref:
        assert ours.grid == ref.grid
        assert ours.vertical_axis == ref.vertical_axis
        assert ours.times == ref.times


def assert_same_values(ours_path, ref_path, differences):
    """Every value within its packing steps, after undoing ``differences`` on the reference."""
    with (
        arlmet.open_dataset(ours_path) as ours,
        arlmet.open_dataset(ref_path) as ref,
    ):
        ref = ref.rename({k: v for k, v in REFERENCE_NAMES.items() if k in ref})
        assert set(ours.data_vars) == set(ref.data_vars)
        for name in ours.data_vars:
            undo, steps = differences.get(name, (lambda x: x, 1))
            # The allowance follows each record's own packing step (undo is
            # linear, so it scales the step too): 1e-6 for TPP1, 8 for CAPE.
            step = np.maximum(
                packing_steps(ours_path, name, ours[name]),
                abs(undo(1.0)) * packing_steps(ref_path, name, ref[name]),
            )
            over = np.abs(ours[name].values - undo(ref[name].values)) - steps * step
            assert (over <= 0).all(), (
                f"{name} exceeds {steps} packing steps by {over.max():.3g}"
            )


@pytest.fixture(scope="module")
def era5_files(tmp_path_factory):
    """from_era5's file and era52arl's, from the same two ERA5 hours."""
    ours = tmp_path_factory.mktemp("era5") / "from_era5.arl"
    with (
        xr.open_dataset(ERA5 / "pl.nc") as pl,
        xr.open_dataset(ERA5 / "sl.nc") as sl,
    ):
        arlmet.write_dataset(from_era5(pl, sl), ours)
    return ours, ERA5 / "era52arl.arl"


def test_from_era5_writes_era52arls_grid_levels_and_records(era5_files):
    assert_same_grid_levels_and_times(*era5_files)
    assert records(era5_files[0]) == records(era5_files[1])


def test_from_era5_writes_era52arls_values(era5_files):
    # A TPP1 comparison is empty if the input has no rain.
    with arlmet.open_dataset(era5_files[1]) as ref:
        assert (ref["TPP1"] > 0).any()
    assert_same_values(*era5_files, ERA52ARL_DIFFERENCES)


@pytest.fixture(scope="module")
def era5_model_level_files(tmp_path_factory):
    """from_era5's file and api2arl's, from the same two hours of ERA5 model levels."""
    ours = tmp_path_factory.mktemp("era5-ml") / "from_era5.arl"
    with (
        xr.open_dataset(ERA5_MODEL_LEVELS / "ml.nc") as ml,
        xr.open_dataset(ERA5_MODEL_LEVELS / "sl.nc") as sl,
    ):
        arlmet.write_dataset(from_era5(ml, sl), ours)
    return ours, ERA5_MODEL_LEVELS / "api2arl.arl"


def test_from_era5_writes_api2arls_grid_levels_and_records(era5_model_level_files):
    assert_same_grid_levels_and_times(*era5_model_level_files)
    # api2arl writes no DIFW record after WWND.
    ours, ref = map(records, era5_model_level_files)
    assert {r[:2] for r in ours} == ref


def test_from_era5_writes_api2arls_values(era5_model_level_files):
    assert_same_values(*era5_model_level_files, API2ARL_ERA5_DIFFERENCES)


@pytest.fixture(scope="module")
def gfs_files(tmp_path_factory):
    """from_gfs's file and api2arl's, from the same two GDAS forecast hours."""
    ours = tmp_path_factory.mktemp("gfs") / "from_gfs.arl"
    # One netCDF group per Dataset cfgrib.open_datasets returned.
    datasets = []
    for hour in ("f003", "f006"):
        path = GFS / f"gdas_{hour}.nc"
        with netCDF4.Dataset(path) as nc:
            groups = list(nc.groups)
        datasets += [xr.load_dataset(path, group=g) for g in groups]
    arlmet.write_dataset(from_gfs(datasets), ours)
    return ours, GFS / "api2arl.arl"


def test_from_gfs_writes_api2arls_grid_levels_and_records(gfs_files):
    assert_same_grid_levels_and_times(*gfs_files)
    assert records(gfs_files[0]) == records(gfs_files[1])


def test_from_gfs_writes_api2arls_values(gfs_files):
    with arlmet.open_dataset(gfs_files[1]) as ref:
        assert (ref["TPPT"] > 0).any()
    # Both files are packed from the same GRIB values.
    assert_same_values(*gfs_files, {})
