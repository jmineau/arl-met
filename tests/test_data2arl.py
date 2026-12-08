"""
Converters against the ARL file HYSPLIT's own data2arl program wrote from the same input.

The input and HYSPLIT's file are in ``validation/converters``; its README says
how they were made.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import arlmet
from arlmet.converters import from_era5

ERA5 = Path(__file__).parent.parent / "validation" / "converters" / "era52arl"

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


def packing_steps(path, name, var):
    """The precision each record of ``var`` was packed to, shaped to broadcast against it."""
    with arlmet.File(path) as f:
        precision = {
            (i, r.variable.replace("LTHF", "LHTF"), r.level): r.header.precision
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
    with arlmet.File(era5_files[0]) as ours, arlmet.File(era5_files[1]) as ref:
        assert ours.grid == ref.grid
        assert ours.vertical_axis == ref.vertical_axis
        assert ours.times == ref.times

        def records(file):  # era52arl names the latent heat flux LTHF
            return {
                (
                    r.variable.replace("LTHF", "LHTF"),
                    r.level,
                    *(d.variable for d in r.diffs),
                )
                for r in file[file.times[0]].records
            }

        assert records(ours) == records(ref)


def test_from_era5_writes_era52arls_values(era5_files):
    with (
        arlmet.open_dataset(era5_files[0]) as ours,
        arlmet.open_dataset(era5_files[1]) as ref,
    ):
        ref = ref.rename(LTHF="LHTF")
        assert set(ours.data_vars) == set(ref.data_vars)
        # A TPP1 comparison is empty if the input has no rain.
        assert (ref["TPP1"] > 0).any()
        for name in ours.data_vars:
            undo, steps = ERA52ARL_DIFFERENCES.get(name, (lambda x: x, 1))
            # The allowance follows each record's own packing step (undo is
            # linear, so it scales the step too): 1e-6 for TPP1, 8 for CAPE.
            step = np.maximum(
                packing_steps(era5_files[0], name, ours[name]),
                abs(undo(1.0)) * packing_steps(era5_files[1], name, ref[name]),
            )
            over = np.abs(ours[name].values - undo(ref[name].values)) - steps * step
            assert (over <= 0).all(), (
                f"{name} exceeds {steps} packing steps by {over.max():.3g}"
            )
