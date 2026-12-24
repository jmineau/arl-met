"""Tests for arlmet.converters: other models' output to an ARL Dataset."""

import inspect

import docutils.core
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from docutils import nodes

import arlmet
from arlmet.converters import (
    GFS_HPBL,
    from_era5,
    from_flex_extract,
    from_gfs,
    from_icon,
    from_wrf,
)
from arlmet.converters._common import latlon_grid

TIMES = pd.date_range("2024-07-18 00:00", periods=2, freq="h")
# 25 x 25 cells hold the index record (50 + nx * ny bytes per record).
LATS = np.arange(46.0, 40.0 - 0.01, -0.25)  # north to south, as ERA5 stores them
LONS = np.arange(-116.0, -110.0 + 0.01, 0.25)
PRESSURES = np.array([500.0, 700.0, 850.0, 1000.0])  # as the CDS lists them


def _field(rng, base, scale, shape):
    """A smooth field from ``base`` to ``base + scale``, as packing expects."""
    *outer, ny, nx = shape
    y, x = np.meshgrid(np.linspace(0, 3, ny), np.linspace(0, 2, nx), indexing="ij")
    phase = rng.random((*outer, 1, 1)) * 6.0
    pattern = 0.5 + 0.5 * np.sin(x + phase) * np.cos(y - phase)
    return (base + scale * pattern).astype(np.float32)


def era5_pressure_levels(
    times=TIMES, *, time_dim="valid_time", level_dim="pressure_level"
):
    """Made-up ERA5 pressure-level fields, named as a CDS netCDF download has them."""
    rng = np.random.default_rng(0)
    shape = (len(times), len(PRESSURES), len(LATS), len(LONS))
    dims = (time_dim, level_dim, "latitude", "longitude")
    data = {
        "z": _field(rng, 1.0e4, 5.0e4, shape),
        "t": _field(rng, 250.0, 40.0, shape),
        "u": _field(rng, -10.0, 20.0, shape),
        "v": _field(rng, -10.0, 20.0, shape),
        "w": _field(rng, -0.5, 1.0, shape),
        "r": _field(rng, 0.0, 100.0, shape),
        "q": _field(rng, 0.0, 0.01, shape),
        "o3": _field(rng, 0.0, 1e-6, shape),  # not converted
    }
    return xr.Dataset(
        {name: (dims, values) for name, values in data.items()},
        coords={
            time_dim: times,
            level_dim: PRESSURES,
            "latitude": LATS,
            "longitude": LONS,
            "number": 0,
            "expver": (time_dim, ["0001"] * len(times)),
        },
    )


def era5_single_levels(times=TIMES, *, time_dim="valid_time"):
    """Made-up ERA5 single-level fields (instantaneous and accumulated merged)."""
    rng = np.random.default_rng(1)
    shape = (len(times), len(LATS), len(LONS))
    dims = (time_dim, "latitude", "longitude")
    data = {
        "sp": _field(rng, 8.0e4, 2.0e4, shape),
        "z": _field(rng, 1.0e4, 2.0e4, shape),
        "t2m": _field(rng, 280.0, 20.0, shape),
        "d2m": _field(rng, 270.0, 10.0, shape),
        "u10": _field(rng, -5.0, 10.0, shape),
        "v10": _field(rng, -5.0, 10.0, shape),
        "blh": _field(rng, 100.0, 2000.0, shape),
        "cape": _field(rng, 0.0, 500.0, shape),
        "tcc": _field(rng, 0.0, 1.0, shape),
        "tp": _field(rng, 0.0, 0.002, shape),
        "sshf": _field(rng, -1.0e6, 1.2e6, shape),
        "slhf": _field(rng, -1.0e6, 1.0e6, shape),
        "ssrd": _field(rng, 0.0, 3.0e6, shape),
        "zust": _field(rng, 0.0, 1.0, shape),
    }
    return xr.Dataset(
        {name: (dims, values) for name, values in data.items()},
        coords={time_dim: times, "latitude": LATS, "longitude": LONS},
    )


@pytest.fixture
def pl():
    return era5_pressure_levels()


@pytest.fixture
def sfc():
    return era5_single_levels()


class TestFromEra5:
    def test_layout_is_open_datasets(self, pl, sfc):
        ds = from_era5(pl, sfc)
        assert ds.attrs["source"] == "ERA5"
        assert ds.attrs["vertical_flag"] == 2
        assert ds.attrs["arlmet_version"] == arlmet.__version__
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")
        assert ds["PRSS"].dims == ("time", "lat", "lon")
        assert ds["level"].values.tolist() == [1, 2, 3, 4]
        # Levels from the highest pressure up; the surface is 0.
        assert ds["pressure"].values.tolist() == [1000.0, 850.0, 700.0, 500.0]
        assert ds.arl.vertical_axis.levels.tolist() == [
            0.0,
            1000.0,
            850.0,
            700.0,
            500.0,
        ]
        assert ds["forecast_hour"].values.tolist() == [0, 0]
        assert "o3" not in ds and "O3" not in ds
        assert set(ds.data_vars) == {
            "HGTS", "TEMP", "UWND", "VWND", "WWND", "RELH", "SPHU",
            "PRSS", "SHGT", "T02M", "DP2M", "U10M", "V10M", "PBLH",
            "CAPE", "TCLD", "TPP1", "SHTF", "LHTF", "DSWF", "USTR",
        }  # fmt: skip

    def test_grid_runs_south_to_north_and_east(self, pl, sfc):
        ds = from_era5(pl, sfc)
        grid = ds.arl.grid
        assert grid.is_latlon
        assert (grid.nx, grid.ny) == (25, 25)
        proj = grid.projection
        assert proj.sync_lat == 40.0
        assert proj.sync_lon == 244.0  # -116, east of Greenwich
        assert proj.pole_lat == 46.0
        assert proj.pole_lon == 250.0
        assert (proj.tangent_lat, proj.tangent_lon) == (0.25, 0.25)
        np.testing.assert_allclose(ds["lat"].values, LATS[::-1])
        np.testing.assert_allclose(ds["lon"].values, LONS)

    def test_values_are_flipped_reordered_and_converted(self, pl, sfc):
        ds = from_era5(pl, sfc)
        # Output row 0 is ERA5's last (southernmost) row; level 1 is 1000 hPa.
        np.testing.assert_allclose(
            ds["HGTS"].isel(time=1, level=0).values,
            pl["z"].isel(valid_time=1, pressure_level=3).values[::-1] / 9.80665,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            ds["TEMP"].isel(time=0, level=3).values,
            pl["t"].isel(valid_time=0, pressure_level=0).values[::-1],
        )
        np.testing.assert_allclose(
            ds["WWND"].values, pl["w"].values[:, ::-1, ::-1] * 0.01, rtol=1e-6
        )
        flip = (slice(None), slice(None, None, -1))
        np.testing.assert_allclose(
            ds["PRSS"].values, sfc["sp"].values[flip] * 0.01, rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["TCLD"].values, sfc["tcc"].values[flip] * 100, rtol=1e-6
        )
        np.testing.assert_allclose(ds["TPP1"].values, sfc["tp"].values[flip])

    def test_fluxes_are_positive_upward_per_second(self, pl, sfc):
        ds = from_era5(pl, sfc)
        flip = (slice(None), slice(None, None, -1))
        np.testing.assert_allclose(
            ds["SHTF"].values, -sfc["sshf"].values[flip] / 3600.0, rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["LHTF"].values, -sfc["slhf"].values[flip] / 3600.0, rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["DSWF"].values, sfc["ssrd"].values[flip] / 3600.0, rtol=1e-6
        )

    def test_units_and_dif_records(self, pl, sfc):
        ds = from_era5(pl, sfc)
        assert ds["WWND"].attrs == {"units": "hPa s-1", "diff": "DIFW"}
        assert ds["TPP1"].attrs == {"units": "m", "diff": "DIFR"}
        assert ds["HGTS"].attrs == {"units": "m"}

    def test_written_file_holds_the_fields(self, pl, sfc, tmp_path):
        ds = from_era5(pl, sfc)
        dest = tmp_path / "era5.arl"
        arlmet.write_dataset(ds, dest)
        back = arlmet.open_dataset(dest)
        assert back.arl.grid == ds.arl.grid
        assert back.arl.vertical_axis.levels.tolist() == [
            0.0,
            1000.0,
            850.0,
            700.0,
            500.0,
        ]
        pd.testing.assert_index_equal(back.indexes["time"], ds.indexes["time"])
        for name in ("TEMP", "UWND", "PRSS", "SHTF", "TPP1"):
            # Packing keeps about 1/1000 of a field's range.
            span = float(ds[name].max() - ds[name].min())
            np.testing.assert_allclose(
                back[name].values, ds[name].values, rtol=0, atol=1e-3 * span
            )
        # WWND with its DIFW record reads back closer than packing alone.
        np.testing.assert_allclose(back["WWND"].values, ds["WWND"].values, atol=1e-6)
        with arlmet.File(dest) as met:
            records = met[met.times[0]]
            assert [d.variable for d in records[(1, "WWND")].diffs] == ["DIFW"]
            assert [d.variable for d in records[(0, "TPP1")].diffs] == ["DIFR"]

    def test_open_then_write_keeps_the_diff_records(self, pl, sfc, tmp_path):
        ds = from_era5(pl, sfc)
        first, second = tmp_path / "a.arl", tmp_path / "b.arl"
        arlmet.write_dataset(ds, first)
        back = arlmet.open_dataset(first)
        assert back["WWND"].attrs["diff"] == "DIFW"
        assert back["TPP1"].attrs["diff"] == "DIFR"
        assert "diff" not in back["TEMP"].attrs
        arlmet.write_dataset(back, second)
        for path in (first, second):
            with arlmet.File(path) as met:
                records = met[met.times[0]]
                assert [d.variable for d in records[(1, "WWND")].diffs] == ["DIFW"]
                assert [d.variable for d in records[(0, "TPP1")].diffs] == ["DIFR"]
        # The second file is as close to the original as the first, not 8-bit.
        err = abs(arlmet.open_dataset(second)["WWND"] - ds["WWND"]).max().item()
        assert err < 1e-6

    def test_lazy_inputs_stay_lazy(self, pl, sfc):
        ds = from_era5(pl.chunk({"valid_time": 1}), sfc.chunk({"valid_time": 1}))
        assert ds["TEMP"].chunks is not None
        assert ds["WWND"].chunks is not None

    def test_old_cds_and_cfgrib_names(self, sfc):
        expected = from_era5(era5_pressure_levels(), sfc)
        old = era5_pressure_levels(time_dim="time", level_dim="level")
        cfgrib = era5_pressure_levels(time_dim="time", level_dim="isobaricInhPa")
        for upper in (old, cfgrib):
            ds = from_era5(upper, era5_single_levels(time_dim="time"))
            xr.testing.assert_identical(ds, expected)

    def test_levels_in_either_order(self, pl, sfc):
        expected = from_era5(pl, sfc)
        flipped = pl.isel(pressure_level=slice(None, None, -1))
        xr.testing.assert_identical(from_era5(flipped, sfc), expected)

    def test_one_time_step_as_a_scalar(self, pl, sfc):
        ds = from_era5(pl.isel(valid_time=0), sfc.isel(valid_time=0))
        assert ds.sizes["time"] == 1
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")

    def test_one_level_as_a_scalar(self, sfc):
        # cfgrib squeezes a single pressure level to a scalar coordinate.
        one = era5_pressure_levels(level_dim="isobaricInhPa").isel(isobaricInhPa=[0])
        expected = from_era5(one, sfc)
        ds = from_era5(one.isel(isobaricInhPa=0), sfc)
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")
        assert ds["pressure"].values.tolist() == [500.0]
        xr.testing.assert_identical(ds, expected)

    def test_one_time_step_and_one_level_as_scalars(self, sfc):
        one = era5_pressure_levels(level_dim="isobaricInhPa").isel(isobaricInhPa=[0])
        ds = from_era5(one.isel(isobaricInhPa=0, valid_time=0), sfc.isel(valid_time=0))
        assert ds.sizes["time"] == ds.sizes["level"] == 1
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")

    def test_surface_times_follow_the_pressure_levels(self, pl):
        more = pd.date_range(TIMES[0] - pd.Timedelta("1h"), periods=4, freq="h")
        sfc = era5_single_levels(more)
        ds = from_era5(pl, sfc)
        # assert_index_equal(check_freq=...) needs pandas 2.1; compare the values.
        assert ds.indexes["time"].name == "time"
        assert list(ds.indexes["time"]) == list(TIMES)
        np.testing.assert_allclose(
            ds["T02M"].isel(time=0).values, sfc["t2m"].isel(valid_time=1).values[::-1]
        )

    @pytest.mark.parametrize("model_levels", [False, True])
    def test_steps_not_an_hour_apart_warn_about_tpp1(self, model_levels):
        # tp is the last hour's rain; HYSPLIT would spread it over 3 hours (#384).
        times = pd.date_range("2024-07-18", periods=2, freq="3h")
        levels = era5_model_levels() if model_levels else era5_pressure_levels(times)
        if model_levels:
            levels = levels.assign_coords(valid_time=times)
        sfc = era5_single_levels(times)
        with pytest.warns(UserWarning, match="3 hours apart"):
            from_era5(levels, sfc)
        from_era5(levels, sfc.drop_vars("tp"))  # no TPP1, no warning

    def test_missing_surface_time_raises(self, pl):
        with pytest.raises(ValueError, match="lacks 1 valid time"):
            from_era5(pl, era5_single_levels(TIMES[:1]))

    def test_different_grids_raise(self, pl, sfc):
        with pytest.raises(ValueError, match="different grids"):
            from_era5(pl, sfc.isel(longitude=slice(1, None)))

    def test_ensemble_dimension_raises(self, pl, sfc):
        members = xr.concat([pl, pl], dim="number")
        with pytest.raises(ValueError, match=r"\['number'\]"):
            from_era5(members, sfc)

    def test_forecast_step_dimension_raises(self, pl, sfc):
        steps = sfc.expand_dims(step=[1, 2])
        with pytest.raises(ValueError, match="'step' dimension"):
            from_era5(pl, steps)

    def test_no_known_variables_raises(self, pl, sfc):
        with pytest.raises(ValueError, match="none of the variables"):
            from_era5(pl[["o3"]], sfc)


MODEL_LEVELS = np.array([100, 120, 130, 137])  # top down, as the CDS lists them


def era5_model_levels(levels=MODEL_LEVELS, *, level_dim="model_level"):
    """Made-up ERA5 model-level fields, named as a CDS netCDF download has them."""
    rng = np.random.default_rng(2)
    shape = (len(TIMES), len(levels), len(LATS), len(LONS))
    dims = ("valid_time", level_dim, "latitude", "longitude")
    data = {
        "t": _field(rng, 250.0, 40.0, shape),
        "u": _field(rng, -10.0, 20.0, shape),
        "v": _field(rng, -10.0, 20.0, shape),
        "w": _field(rng, -0.5, 1.0, shape),
        "q": _field(rng, 0.0, 0.01, shape),
        "clwc": _field(rng, 0.0, 1e-4, shape),  # not converted
    }
    return xr.Dataset(
        {name: (dims, values) for name, values in data.items()},
        coords={
            "valid_time": TIMES,
            level_dim: levels,
            "latitude": LATS,
            "longitude": LONS,
        },
    )


def _nint(x):
    """Fortran's NINT: the nearest whole number, halves away from zero."""
    return float(np.sign(x) * np.floor(abs(x) + 0.5))


def api2arl_levels(pv):
    """
    Return HYSPLIT's ``api2arl`` levels from the lowest model level up.

    Its ECMWF hybrid section, transcribed: ``pv`` is a GRIB message's ``a``
    then ``b`` of every half level, top down.
    """
    n = len(pv) // 2
    height = [0.0, *pv]  # Fortran's height(1:2n)
    sigmaz = [0.0] * (n + 1)
    for k in range(n, 1, -1):
        offset = _nint(0.5 * (height[k] + height[k - 1]) / 100.0)
        sigmav = 0.5 * (height[k + n] + height[k + n - 1])
        sigmaz[n - k + 1] = offset + sigmav
    return sigmaz[1:n]


class TestFromEra5ModelLevels:
    def test_l137_coefficients_are_ecmwfs(self):
        from arlmet.converters._l137 import L137_A, L137_B

        assert len(L137_A) == len(L137_B) == 138
        # ECMWF's L137 table: half levels 0, 1, 86 and the last two.
        assert (L137_A[0], L137_A[1], L137_A[86]) == (0.0, 2.000365, 20442.078125)
        assert (L137_B[0], L137_B[136], L137_B[137]) == (0.0, 0.99763, 1.0)
        assert L137_A[137] == 0.0
        assert L137_B[54] == 0.0 < L137_B[55]
        # Half-level pressures fall from the ground up at any surface pressure.
        for sp in (50000.0, 101325.0):
            p = np.asarray(L137_A) + np.asarray(L137_B) * sp
            assert np.all(np.diff(p) > 0)

    def test_levels_are_api2arls(self):
        from arlmet.converters._era5 import _hybrid_levels
        from arlmet.converters._l137 import L137_A, L137_B

        expected = api2arl_levels([*L137_A, *L137_B])
        assert len(expected) == 137
        assert _hybrid_levels(range(137, 0, -1)) == expected

    def test_layout_is_a_hybrid_open_dataset(self, sfc):
        ds = from_era5(era5_model_levels(), sfc)
        assert ds.attrs["source"] == "ERA5"
        assert ds.attrs["vertical_flag"] == 4
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")
        assert ds["level"].values.tolist() == [1, 2, 3, 4]
        axis = ds.arl.vertical_axis
        assert isinstance(axis, arlmet.HybridAxis)
        # The ground first as 1, then model levels 137, 130, 120, 100.
        from arlmet.converters._era5 import _hybrid_levels

        np.testing.assert_allclose(
            axis.levels[1:], _hybrid_levels([137, 130, 120, 100]), atol=5e-3
        )
        assert axis.levels[0] == 1.0
        # The values are offset plus sigma, so no sigma name, units or CF name (#311).
        hybrid = ds["hybrid"]
        assert "sigma" not in ds.coords
        assert hybrid.values.tolist() == axis.levels[1:].tolist()
        assert "units" not in hybrid.attrs
        assert "standard_name" not in hybrid.attrs
        assert "offset in hPa" in hybrid.attrs["description"]
        assert set(ds.data_vars) == {
            "TEMP", "UWND", "VWND", "WWND", "SPHU",
            "PRSS", "SHGT", "T02M", "DP2M", "U10M", "V10M", "PBLH",
            "CAPE", "TCLD", "TPP1", "SHTF", "LHTF", "DSWF", "USTR",
        }  # fmt: skip

    def test_values_from_the_lowest_level_up(self, sfc):
        ml = era5_model_levels()
        ds = from_era5(ml, sfc)
        # Level 1 is model level 137 (ERA5's last); rows south to north.
        np.testing.assert_allclose(
            ds["TEMP"].isel(time=1, level=0).values,
            ml["t"].isel(valid_time=1, model_level=3).values[::-1],
        )
        np.testing.assert_allclose(
            ds["WWND"].values, ml["w"].values[:, ::-1, ::-1] * 0.01, rtol=1e-6
        )
        assert ds["WWND"].attrs == {"units": "hPa s-1", "diff": "DIFW"}
        np.testing.assert_allclose(ds["SPHU"].values, ml["q"].values[:, ::-1, ::-1])

    def test_cfgrib_names(self, sfc):
        expected = from_era5(era5_model_levels(), sfc)
        cfgrib = era5_model_levels(level_dim="hybrid")
        xr.testing.assert_identical(from_era5(cfgrib, sfc), expected)

    def test_one_level_as_a_scalar(self, sfc):
        one = era5_model_levels(level_dim="hybrid").isel(hybrid=[0])
        expected = from_era5(one, sfc)
        ds = from_era5(one.isel(hybrid=0), sfc)
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")
        assert ds.sizes["level"] == 1
        xr.testing.assert_identical(ds, expected)

    def test_written_file_is_hybrid_and_reads_back(self, sfc, tmp_path):
        ds = from_era5(era5_model_levels(), sfc)
        dest = tmp_path / "era5_ml.arl"
        arlmet.write_dataset(ds, dest)
        with arlmet.File(dest) as met:
            axis = met.vertical_axis
            assert isinstance(axis, arlmet.HybridAxis)
            # Stored as api2arl's six characters: model level 137 is .99882.
            assert axis.levels.tolist()[:2] == [1.0, 0.99882]
            # HYSPLIT's pressure of level 137 at 1013.25 hPa, as ERA5's within
            # the rounding of the stored sigma.
            p = axis.to_pressure(surface_pressure=1013.25)
            assert abs(p[1] - (0.5 * (1.0 + 0.99763) * 1013.25)) < 0.01
        back = arlmet.open_dataset(dest)
        np.testing.assert_allclose(back["WWND"].values, ds["WWND"].values, atol=1e-6)

    def test_top_levels_that_round_together_raise(self, sfc):
        ml = era5_model_levels(np.arange(1, 138))
        with pytest.raises(ValueError, match="model level 23 is stored as the same"):
            from_era5(ml, sfc)

    def test_lowest_98_levels_convert(self):
        from arlmet.converters._era5 import _hybrid_axis

        axis = _hybrid_axis(list(range(137, 39, -1)))
        # The ground, then model levels 137 to 40: HYSPLIT's MLVL of 99.
        assert len(axis.levels) == 99

    def test_more_than_98_levels_raise(self, sfc):
        # Levels 39 to 137 store distinct pressures, but with the surface are
        # 100 levels, one more than HYSPLIT reads.
        ml = era5_model_levels(np.arange(39, 138))
        with pytest.raises(ValueError, match="at most 98 above.*levels 40 to 137"):
            from_era5(ml, sfc)

    def test_collision_message_keeps_at_most_98(self, sfc):
        ml = era5_model_levels(np.arange(1, 138))
        with pytest.raises(ValueError, match="levels 40 to 137"):
            from_era5(ml, sfc)

    def test_level_outside_l137_raises(self, sfc):
        with pytest.raises(ValueError, match="1 to 137, got 138"):
            from_era5(era5_model_levels(np.array([130, 138])), sfc)

    def test_fractional_level_raises(self, sfc):
        with pytest.raises(ValueError, match="whole numbers.*got 136.5"):
            from_era5(era5_model_levels(np.array([137.0, 136.5])), sfc)

    def test_no_surface_pressure_raises(self, sfc):
        with pytest.raises(ValueError, match="no surface pressure 'sp'"):
            from_era5(era5_model_levels(), sfc.drop_vars("sp"))


# ---- ERA5 as flex_extract writes it, as cfgrib.open_datasets() returns it ----

FE_LONS = np.arange(245.0, 251.0 + 0.01, 0.25)  # the model levels' and sp's
FE_LEVELS = np.array([1.0, 20.0, 23.0, 24.0, 25.0, 100.0, 130.0, 137.0])


def flex_extract_file(valid_time, *, seed=0, levels=FE_LEVELS, lons=FE_LONS):
    """
    The cfgrib Datasets of one made-up flex_extract ``EAyymmddhh`` file.

    Laid out as flex_extract 7.1.2's: model levels and ``sp`` on longitudes
    from 0 to 360, the other surface fields from -180 to 180, the fluxes as
    rates under ERA5's accumulated names, the precipitation (mm h-1) with a
    ``step`` dimension of three, and the invariants at another time.
    """
    rng = np.random.default_rng(seed)
    valid_time = pd.Timestamp(valid_time)
    ny, nx = len(LATS), len(lons)
    flat = ("latitude", "longitude")

    def f(base, scale, shape=(ny, nx)):
        return _field(rng, base, scale, shape)

    def cube(variables, lons, *, time=valid_time, extra=None, step_type="instant"):
        coords = {
            "time": time,
            "step": pd.Timedelta(0),
            "valid_time": time,
            "latitude": LATS,
            "longitude": lons,
            **(extra or {}),
        }
        attrs = {"GRIB_stepType": step_type}
        return xr.Dataset(
            {n: (dims, v, attrs) for n, (dims, v) in variables.items()}, coords=coords
        )

    up = (len(levels), ny, nx)
    upper_dims = ("hybrid", *flat)
    west = np.sort(np.where(lons >= 180.0, lons - 360.0, lons))
    steps = pd.to_timedelta([0, 1, 2], unit="h")
    precip = xr.Dataset(
        {
            "lsp": (("step", *flat), f(0.0, 2.0, (3, ny, nx))),
            "cp": (("step", *flat), f(0.0, 5.0, (3, ny, nx))),
        },
        coords={
            "number": 0,
            "time": valid_time,
            "step": steps,
            "surface": 0.0,
            "latitude": LATS,
            "longitude": west,
            "valid_time": ("step", valid_time + steps),
        },
    )
    return [
        cube(
            {
                "etadot": (upper_dims, f(-1e-4, 2e-4, up)),
                "t": (upper_dims, f(220.0, 80.0, up)),
                "u": (upper_dims, f(-10.0, 20.0, up)),
                "v": (upper_dims, f(-10.0, 20.0, up)),
                "q": (upper_dims, f(0.0, 0.01, up)),
                "clwc": (upper_dims, f(0.0, 1e-4, up)),
            },
            lons,
            extra={"hybrid": levels},
        ),
        cube(
            {"cvl": (flat, f(0.0, 1.0)), "fsr": (flat, f(0.0, 1.0))},
            west,
            time=valid_time.normalize(),
            extra={"number": 0, "surface": 0.0},
        ),
        cube(
            {
                "z": (flat, f(0.0, 30000.0)),
                "msl": (flat, f(1.0e5, 2.0e3)),
                "tcc": (flat, f(0.0, 1.0)),
                "u10": (flat, f(-5.0, 10.0)),
                "v10": (flat, f(-5.0, 10.0)),
                "t2m": (flat, f(280.0, 25.0)),
                "d2m": (flat, f(260.0, 25.0)),
                "sshf": (flat, f(-600.0, 640.0)),
                "ssr": (flat, f(200.0, 800.0)),
                "ewss": (flat, f(-1.0, 3.0)),
                "nsss": (flat, f(-2.0, 4.0)),
            },
            west,
            extra={"number": 0, "surface": 0.0},
            step_type="accum",
        ),
        cube({"sp": (flat, f(7.0e4, 3.0e4))}, lons, extra={"surface": 1.0}),
        precip,
    ]


FE_TIMES = pd.date_range("2023-05-31 18:00", periods=2, freq="h")


@pytest.fixture
def fe_files():
    return [flex_extract_file(t, seed=i) for i, t in enumerate(FE_TIMES)]


class TestFromFlexExtract:
    def test_steps_not_an_hour_apart_warn_about_tpp1(self):
        times = pd.date_range("2023-05-31 18:00", periods=2, freq="3h")
        files = [d for i, t in enumerate(times) for d in flex_extract_file(t, seed=i)]
        with pytest.warns(UserWarning, match="3 hours apart"):
            from_flex_extract(files)

    def test_layout_is_a_hybrid_open_dataset(self, fe_files):
        ds = from_flex_extract([d for f in fe_files for d in f])
        assert ds.attrs["source"] == "ERA5"
        assert ds.attrs["vertical_flag"] == 4
        assert ds["time"].values.tolist() == FE_TIMES.values.tolist()
        assert set(ds.data_vars) == {
            "TEMP", "UWND", "VWND", "SPHU",
            "PRSS", "MSLP", "SHGT", "T02M", "DP2M", "U10M", "V10M", "TCLD",
            "SHTF", "DSWF", "USTR", "TPP1",
        }  # fmt: skip
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")
        # Every field on the model levels' longitudes, one grid.
        np.testing.assert_allclose(ds["lon"].values % 360.0, FE_LONS)
        assert ds.sizes["lon"] == len(FE_LONS)

    def test_a_global_grid_is_put_on_0_to_360(self):
        lons = np.arange(0.0, 360.0, 30.0)
        files = flex_extract_file(FE_TIMES[0], lons=lons)
        ds = from_flex_extract(files)

        np.testing.assert_allclose(ds["lon"].values, lons)
        # t2m is on -180 to 180: its column at -150 is the grid's at 210.
        t2m = files[2]["t2m"].sel(longitude=-150.0).sortby("latitude")
        np.testing.assert_allclose(
            ds["T02M"].isel(time=0).sel(lon=210.0).values, t2m.values, rtol=1e-6
        )

    def test_levels_above_24_are_left_out(self, fe_files):
        from arlmet.converters._era5 import _hybrid_levels

        ds = from_flex_extract(fe_files[0])
        # The ground, then model levels 137, 130, 100, 25 and 24.
        np.testing.assert_allclose(
            ds.arl.vertical_axis.levels[1:],
            _hybrid_levels([137, 130, 100, 25, 24]),
            atol=5e-3,
        )
        upper = fe_files[0][0]
        np.testing.assert_allclose(
            ds["TEMP"].isel(time=0, level=0).values,
            upper["t"].sel(hybrid=137.0).values[::-1],
        )

    def test_all_137_levels_convert(self, tmp_path):
        # Wide enough for the index record of 99 levels.
        lons = np.arange(194.0, 250.0 + 0.01, 0.25)
        ds = from_flex_extract(
            flex_extract_file(FE_TIMES[0], levels=np.arange(1.0, 138.0), lons=lons)
        )
        # Model levels 137 to 40: HYSPLIT's MLVL (99) counts the surface too.
        assert ds.sizes["level"] == 98
        from arlmet.converters._era5 import _hybrid_levels

        assert ds.arl.vertical_axis.levels[-1] == pytest.approx(
            _hybrid_levels([40])[0], abs=5e-3
        )
        arlmet.write_dataset(ds, tmp_path / "era5.arl")
        # The index record's level count, surface included, is what metset
        # checks against MLVL.
        assert len(arlmet.File(tmp_path / "era5.arl").vertical_axis.levels) == 99

    def test_fluxes_are_read_as_rates(self, fe_files):
        sfc = fe_files[0][2]
        ds = from_flex_extract(fe_files[0])
        # Positive upward, and not divided by 3600.
        np.testing.assert_allclose(
            ds["SHTF"].isel(time=0).values, -sfc["sshf"].values[::-1], rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["DSWF"].isel(time=0).values, sfc["ssr"].values[::-1], rtol=1e-6
        )
        assert ds["SHTF"].attrs == {"units": "W m-2"}

    def test_friction_velocity_from_the_stress(self, fe_files):
        sfc, sp = fe_files[0][2], fe_files[0][3]["sp"]
        ds = from_flex_extract(fe_files[0])
        rho = sp.values / (arlmet.vertical.R_D * sfc["t2m"].values)
        stress = np.hypot(sfc["ewss"].values, sfc["nsss"].values)
        np.testing.assert_allclose(
            ds["USTR"].isel(time=0).values, np.sqrt(stress / rho)[::-1], rtol=1e-5
        )

    def test_precipitation_at_the_valid_time(self, fe_files):
        precip = fe_files[1][4]
        ds = from_flex_extract([d for f in fe_files for d in f])
        expected = (precip["lsp"] + precip["cp"]).isel(step=0).values[::-1] * 0.001
        np.testing.assert_allclose(ds["TPP1"].isel(time=1).values, expected, rtol=1e-6)
        assert ds["TPP1"].attrs == {"units": "m", "diff": "DIFR"}

    def test_written_file_reads_back(self, fe_files, tmp_path):
        ds = from_flex_extract([d for f in fe_files for d in f])
        dest = tmp_path / "era5.arl"
        arlmet.write_dataset(ds, dest)
        back = arlmet.open_dataset(dest)
        assert back.attrs["vertical_flag"] == 4
        np.testing.assert_allclose(back["USTR"].values, ds["USTR"].values, atol=0.01)

    def test_without_model_levels_raises(self, fe_files):
        with pytest.raises(ValueError, match="model-level fields"):
            from_flex_extract(fe_files[0][1:])

    def test_without_surface_pressure_raises(self, fe_files):
        files = [d for d in fe_files[0] if "sp" not in d]
        with pytest.raises(ValueError, match="surface pressure 'sp'"):
            from_flex_extract(files)


class TestLatlonGrid:
    def test_wraps_across_greenwich(self):
        grid = latlon_grid([0.0, 1.0], [350.0, 355.0, 0.0, 5.0])
        assert grid.projection.sync_lon == 350.0
        assert grid.projection.pole_lon == 365.0
        assert grid.projection.tangent_lon == 5.0
        np.testing.assert_allclose(grid.calculate_coords()["lon"][1], [-10, -5, 0, 5])

    def test_global_grid(self):
        lons = np.arange(0.0, 360.0, 0.25)
        grid = latlon_grid(np.arange(-90.0, 90.01, 0.25), lons)
        assert grid.wraps_lon
        assert (grid.nx, grid.ny) == (1440, 721)

    @pytest.mark.parametrize(
        ("lat", "lon", "match"),
        [
            ([0.0], [0.0, 1.0], "at least two latitude"),
            ([1.0, 0.0], [0.0, 1.0], "Latitude values must increase"),
            ([0.0, 1.0, 3.0], [0.0, 1.0], "Latitude values must increase"),
            ([0.0, 1.0], [0.0, 1.0, 2.5], "Longitude values must increase"),
            ([0.0, 1.0], np.arange(0.0, 361.0, 1.0), "more than 360"),
        ],
    )
    def test_irregular_values_raise(self, lat, lon, match):
        with pytest.raises(ValueError, match=match):
            latlon_grid(lat, lon)


# ---- GFS / GDAS GRIB2, as cfgrib.open_datasets() returns them ----------------

GFS_LATS = np.arange(45.0, 39.0 - 0.01, -0.25)  # north to south, as GRIB stores them
GFS_LONS = np.arange(250.0, 256.0 + 0.01, 0.25)
GFS_PRESSURES = np.array([1000.0, 850.0, 500.0])


def _cube(variables, valid_time, step, level_coord, *, step_type="instant"):
    """One cfgrib Dataset: scalar time, step and valid_time, rows north to south."""
    valid_time = pd.Timestamp(valid_time)
    step = pd.Timedelta(hours=step)
    type_of_level, level = level_coord
    coords = {
        "time": valid_time - step,
        "step": step,
        "valid_time": valid_time,
        "latitude": GFS_LATS,
        "longitude": GFS_LONS,
    }
    if np.ndim(level):
        coords[type_of_level] = level
    else:
        coords[type_of_level] = float(level)
    attrs = {"GRIB_typeOfLevel": type_of_level, "GRIB_stepType": step_type}
    return xr.Dataset(
        {name: (dims, values, attrs) for name, (dims, values) in variables.items()},
        coords=coords,
    )


def gfs_file(valid_time, step, *, seed=0, levels=GFS_PRESSURES, old_names=False):
    """The cfgrib Datasets of one made-up GFS file; accumulations unless an analysis."""
    rng = np.random.default_rng(seed)
    ny, nx = len(GFS_LATS), len(GFS_LONS)
    up = (len(levels), ny, nx)
    upper_dims = ("isobaricInhPa", "latitude", "longitude")
    flat = ("latitude", "longitude")

    def f(base, scale, shape=(ny, nx)):
        return _field(rng, base, scale, shape)

    cubes = [
        _cube(
            {
                "gh": (upper_dims, f(100.0, 5000.0, up)),
                "t": (upper_dims, f(250.0, 40.0, up)),
                "u": (upper_dims, f(-10.0, 20.0, up)),
                "v": (upper_dims, f(-10.0, 20.0, up)),
                "w": (upper_dims, f(-0.5, 1.0, up)),
                "r": (upper_dims, f(0.0, 100.0, up)),
                "absv": (upper_dims, f(0.0, 1e-4, up)),  # not converted
            },
            valid_time,
            step,
            ("isobaricInhPa", levels),
        ),
        # cfgrib's second pressure-level cube (cloud fields): not converted.
        _cube({"tcc": (upper_dims, f(0.0, 100.0, up))}, valid_time, step,
              ("isobaricInhPa", levels)),
        _cube(
            {
                "sp": (flat, f(8.0e4, 2.0e4)),
                "orog": (flat, f(1000.0, 2000.0)),
                "t": (flat, f(270.0, 30.0)),
                "cape": (flat, f(0.0, 500.0)),
            },
            valid_time,
            step,
            ("surface", 0.0),
        ),
        _cube({"t2m": (flat, f(280.0, 20.0)), "r2": (flat, f(10.0, 80.0))},
              valid_time, step, ("heightAboveGround", 2.0)),
        _cube({"u10": (flat, f(-5.0, 10.0)), "v10": (flat, f(-5.0, 10.0))},
              valid_time, step, ("heightAboveGround", 10.0)),
        # Temperature at 80 and 100 m: a level dimension, not converted.
        _cube({"t": (("heightAboveGround", *flat), f(270.0, 30.0, (2, ny, nx)))},
              valid_time, step, ("heightAboveGround", np.array([80.0, 100.0]))),
        _cube({"tcc": (flat, f(0.0, 100.0))}, valid_time, step, ("atmosphere", 0.0)),
        _cube({"prmsl": (flat, f(1.0e5, 3.0e3))}, valid_time, step, ("meanSea", 0.0)),
    ]  # fmt: skip
    if step:
        shtf, dswf = ("shtfl", "dswrf") if old_names else ("avg_ishf", "sdswrf")
        cubes += [
            _cube({"tp": (flat, f(0.0, 5.0))}, valid_time, step, ("surface", 0.0),
                  step_type="accum"),
            _cube({shtf: (flat, f(-50.0, 300.0)), dswf: (flat, f(0.0, 800.0))},
                  valid_time, step, ("surface", 0.0), step_type="avg"),
            # The averaged cloud cover is not TCLD (the instantaneous one is).
            _cube({"tcc": (flat, f(0.0, 100.0))}, valid_time, step,
                  ("atmosphere", 0.0), step_type="avg"),
        ]  # fmt: skip
    return cubes


def _by_name(cubes, name, type_of_level, *, step_type="instant"):
    for cube in cubes:
        attrs = cube[name].attrs if name in cube else {}
        if (attrs.get("GRIB_typeOfLevel"), attrs.get("GRIB_stepType")) == (
            type_of_level,
            step_type,
        ):
            return cube[name]
    raise KeyError(name)


class TestFromGfs:
    def test_analysis(self):
        cubes = gfs_file("2025-09-01 00:00", 0)
        ds = from_gfs(cubes)
        assert ds.attrs["source"] == "GFS"
        assert ds.attrs["vertical_flag"] == 2
        assert ds.sizes["time"] == 1
        assert ds["forecast_hour"].values.tolist() == [0]
        assert ds["pressure"].values.tolist() == [1000.0, 850.0, 500.0]
        assert set(ds.data_vars) == {
            "HGTS", "TEMP", "UWND", "VWND", "WWND", "RELH",
            "PRSS", "SHGT", "TMPS", "CAPE", "T02M", "RH2M", "U10M", "V10M",
            "TCLD", "MSLP",
        }  # fmt: skip
        flip = slice(None, None, -1)
        np.testing.assert_allclose(
            ds["PRSS"].isel(time=0).values,
            _by_name(cubes, "sp", "surface").values[flip] * 0.01,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            ds["WWND"].isel(time=0).values,
            _by_name(cubes, "w", "isobaricInhPa").values[:, flip] * 0.01,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            ds["TMPS"].isel(time=0).values,
            _by_name(cubes, "t", "surface").values[flip],
        )
        grid = ds.arl.grid.projection
        assert (grid.sync_lat, grid.sync_lon, grid.pole_lon) == (39.0, 250.0, 256.0)
        assert all("diff" not in ds[name].attrs for name in ds.data_vars)

    def test_hpbl_is_found_by_its_grib_numbers(self):
        """EcCodes calls NCEP's HPBL ``unknown``; cfgrib's read_keys give its numbers."""
        cubes = gfs_file("2025-09-01 00:00", 0)
        flat = ("latitude", "longitude")
        values = np.full((len(GFS_LATS), len(GFS_LONS)), 800.0, dtype="float32")

        def unknown(numbers):
            cube = _cube({"unknown": (flat, values)}, "2025-09-01 00:00", 0,
                         ("surface", 0.0))  # fmt: skip
            if numbers is not None:
                cube["unknown"].attrs.update(
                    dict(zip([f"GRIB_{k}" for k in GFS_HPBL], numbers, strict=True))
                )
            return cube

        ds = from_gfs([*cubes, unknown((0, 3, 196))])
        np.testing.assert_allclose(ds["PBLH"].values, 800.0)
        assert ds["PBLH"].attrs["units"] == "m"
        # Another parameter ecCodes does not know, or HPBL opened without the
        # keys, is left out.
        for numbers in [(0, 3, 197), None]:
            assert "PBLH" not in from_gfs([*cubes, unknown(numbers)])

    @pytest.mark.parametrize(
        "bbox", [(-108.0, 40.0, -105.0, 43.0), (252.0, 40.0, 255.0, 43.0)],
        ids=["-180-180", "0-360"],
    )  # fmt: skip
    def test_bbox_converts_only_the_cells_inside(self, bbox):
        cubes = gfs_file("2025-09-01 00:00", 0)
        by_hand = [
            d.sel(latitude=slice(43.0, 40.0), longitude=slice(252.0, 255.0))
            for d in cubes
        ]

        ds = from_gfs(cubes, bbox=bbox)

        expected = from_gfs(by_hand)
        assert ds.sizes == expected.sizes
        for name in expected.data_vars:
            np.testing.assert_array_equal(ds[name].values, expected[name].values)
        assert ds.arl.grid == expected.arl.grid

    def test_a_bbox_too_small_for_the_index_record_says_what_to_do(self, tmp_path):
        ds = from_gfs(gfs_file("2025-09-01 00:00", 0), bbox=(252.0, 40.0, 255.0, 43.0))

        dest = tmp_path / "small.arl"
        with pytest.raises(ValueError, match="Use a larger bbox, or fewer levels"):
            arlmet.write_dataset(ds, dest)
        assert not dest.exists()

    def test_bbox_outside_the_grid_is_refused(self):
        with pytest.raises(ValueError, match="does not intersect"):
            from_gfs(gfs_file("2025-09-01 00:00", 0), bbox=(0.0, 0.0, 10.0, 10.0))

    def test_bbox_edge_a_hair_inside_a_column_keeps_it(self):
        # As Grid.window_from_bbox does: 1e-7 degrees is within an edge's tolerance.
        cubes = gfs_file("2025-09-01 00:00", 0)

        ds = from_gfs(cubes, bbox=(252.0000001, 40.0, 255.0, 43.0))

        assert ds.arl.grid == from_gfs(cubes, bbox=(252.0, 40.0, 255.0, 43.0)).arl.grid

    def test_bbox_across_zero_keeps_the_columns_in_order(self, monkeypatch):
        monkeypatch.setitem(globals(), "GFS_LATS", np.arange(45.0, 39.0 - 0.01, -1.0))
        monkeypatch.setitem(globals(), "GFS_LONS", np.arange(0.0, 360.0, 1.0))
        cubes = gfs_file("2025-09-01 00:00", 0)
        by_hand = [
            d.sel(latitude=slice(43.0, 40.0)).isel(longitude=[357, 358, 359, 0, 1, 2])
            for d in cubes
        ]

        ds = from_gfs(cubes, bbox=(-3.0, 40.0, 2.0, 43.0))

        expected = from_gfs(by_hand)
        assert ds.sizes["lon"] == 6
        for name in expected.data_vars:
            np.testing.assert_array_equal(ds[name].values, expected[name].values)
        assert ds.arl.grid == expected.arl.grid

    def test_analysis_takes_fluxes_from_the_previous_forecast(self):
        analysis = gfs_file("2025-09-01 00:00", 0, seed=0)
        forecast = gfs_file("2025-09-01 00:00", 6, seed=1)
        ds = from_gfs([*forecast, *analysis])
        flip = slice(None, None, -1)
        assert ds["forecast_hour"].values.tolist() == [0]
        # Instantaneous fields from the analysis, the bucket's from the forecast.
        np.testing.assert_allclose(
            ds["TEMP"].isel(time=0).values,
            _by_name(analysis, "t", "isobaricInhPa").values[:, flip],
        )
        np.testing.assert_allclose(
            ds["TCLD"].isel(time=0).values,
            _by_name(analysis, "tcc", "atmosphere").values[flip],
        )
        np.testing.assert_allclose(
            ds["TPP6"].isel(time=0).values,
            _by_name(forecast, "tp", "surface", step_type="accum").values[flip] * 0.001,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            ds["SHTF"].isel(time=0).values,
            _by_name(forecast, "avg_ishf", "surface", step_type="avg").values[flip],
        )
        assert ds["TPP6"].attrs == {"units": "m"}

    def test_forecast_run(self):
        cubes = [
            *gfs_file("2025-09-01 06:00", 6, seed=2),
            *gfs_file("2025-09-01 03:00", 3, seed=1),
        ]
        ds = from_gfs(cubes)
        assert ds.indexes["time"].tolist() == [
            pd.Timestamp("2025-09-01 03:00"),
            pd.Timestamp("2025-09-01 06:00"),
        ]
        assert ds["forecast_hour"].values.tolist() == [3, 6]
        assert np.isfinite(ds["TPP6"].values).all()

    def test_a_half_hour_step_is_forecast_hour_2_as_wrf_is(self):
        ds = from_gfs(gfs_file("2025-09-01 01:30", 1.5))
        assert ds["forecast_hour"].values.tolist() == [2]

    def test_time_step_without_a_field_is_written_missing(self, tmp_path):
        cubes = [
            *gfs_file("2025-09-01 00:00", 0),
            *gfs_file("2025-09-01 03:00", 3, seed=1),
        ]
        ds = from_gfs(cubes)
        assert np.isnan(ds["TPP6"].isel(time=0).values).all()
        assert np.isfinite(ds["TPP6"].isel(time=1).values).all()
        dest = tmp_path / "gfs.arl"
        arlmet.write_dataset(ds, dest)
        back = arlmet.open_dataset(dest)
        assert np.isnan(back["TPP6"].isel(time=0).values).all()
        np.testing.assert_allclose(
            back["TPP6"].isel(time=1).values,
            ds["TPP6"].isel(time=1).values,
            atol=1e-3 * float(ds["TPP6"].max()),
        )
        assert back["forecast_hour"].values.tolist() == [0, 3]

    def test_written_file_reads_back_and_samples_as_the_dataset(self, tmp_path):
        ds = from_gfs(
            [
                *gfs_file("2025-09-01 00:00", 0),
                *gfs_file("2025-09-01 03:00", 3, seed=1),
            ]
        )
        dest = tmp_path / "gfs.arl"
        arlmet.write_dataset(ds, dest)

        with arlmet.File(dest) as met:
            assert met.source == "GFS"
            assert met.grid == ds.arl.grid
            assert met.vertical_axis == ds.arl.vertical_axis
        back = arlmet.open_dataset(dest)
        assert back.attrs["vertical_flag"] == 2
        pd.testing.assert_index_equal(back.indexes["time"], ds.indexes["time"])
        assert set(back.data_vars) == set(ds.data_vars)
        for name in ds.data_vars:
            if name == "TPP6":  # missing at the analysis time; checked below
                continue
            # Packing keeps about 1/1000 of a field's range.
            span = float(ds[name].max() - ds[name].min())
            np.testing.assert_allclose(
                back[name].values, ds[name].values, rtol=0, atol=1e-3 * span
            )
        np.testing.assert_allclose(
            back["TPP6"].isel(time=1).values,
            ds["TPP6"].isel(time=1).values,
            atol=1e-3 * float(ds["TPP6"].max()),
        )

        # One cell, every time: the file's value is the Dataset's there.
        j, i = 5, 7
        points = pd.DataFrame(
            {
                "lon": ds["lon"].values[i],
                "lat": ds["lat"].values[j],
                "z": 850.0,
                "time": ds["time"].values,
            }
        )
        got = arlmet.sample_points(dest, points, ["TEMP", "UWND"], z_kind="pressure")
        level = ds["pressure"].values.tolist().index(850.0)
        for name in ("TEMP", "UWND"):
            span = float(ds[name].max() - ds[name].min())
            np.testing.assert_allclose(
                got[name].values,
                ds[name].isel(level=level, lat=j, lon=i).values,
                atol=1e-3 * span,
            )

    def test_older_eccodes_names(self):
        ds = from_gfs(gfs_file("2025-09-01 06:00", 6, old_names=True))
        assert {"SHTF", "DSWF"} <= set(ds.data_vars)

    def test_one_level_as_a_scalar(self):
        # cfgrib squeezes a single pressure level to a scalar coordinate.
        one = gfs_file("2025-09-01 00:00", 0, levels=np.array([850.0]))
        expected = from_gfs(one)
        squeezed = [
            cube.isel(isobaricInhPa=0) if "isobaricInhPa" in cube.dims else cube
            for cube in one
        ]
        ds = from_gfs(squeezed)
        assert ds["TEMP"].dims == ("time", "level", "lat", "lon")
        assert ds["pressure"].values.tolist() == [850.0]
        xr.testing.assert_identical(ds, expected)

    def test_different_levels_raise(self):
        cubes = [
            *gfs_file("2025-09-01 00:00", 0),
            *gfs_file("2025-09-01 03:00", 3, levels=np.array([1000.0, 700.0, 500.0])),
        ]
        with pytest.raises(ValueError, match="different grids or pressure levels"):
            from_gfs(cubes)

    def test_no_pressure_levels_raises(self):
        surface_only = [
            c
            for c in gfs_file("2025-09-01 00:00", 0)
            if "isobaricInhPa" not in c.coords
        ]
        with pytest.raises(ValueError, match="pressure-level fields"):
            from_gfs(surface_only)

    def test_no_scalar_valid_time_raises(self):
        cubes = gfs_file("2025-09-01 00:00", 0)
        stacked = xr.concat([cubes[0], cubes[0]], dim="valid_time")
        with pytest.raises(ValueError, match="scalar 'valid_time'"):
            from_gfs([stacked])


# ---- WRF-ARW output, as xarray opens wrfout files ----------------------------

WRF_ATTRS = {
    "MAP_PROJ": 1,
    "CEN_LAT": 40.0,
    "CEN_LON": -111.0,
    "STAND_LON": -111.0,
    "TRUELAT1": 30.0,
    "TRUELAT2": 60.0,
    "DX": 12000.0,
    "DY": 12000.0,
    "HYBRID_OPT": 0,
    "START_DATE": "2013-06-29_18:00:00",
}


def wrf_output(minutes=(360.0, 420.0, 480.0), *, nx=25, ny=20, nz=3, attrs=None):
    """Made-up wrfout fields, joined along Time, on WRF's staggered dimensions."""
    rng = np.random.default_rng(3)
    nt = len(minutes)
    start = pd.Timestamp("2013-06-29 18:00")
    times = [
        (start + pd.Timedelta(minutes=m)).strftime("%Y-%m-%d_%H:%M:%S").encode()
        for m in minutes
    ]
    mass = ("Time", "bottom_top", "south_north", "west_east")
    flat = ("Time", "south_north", "west_east")

    def f(base, scale, shape):
        return _field(rng, base, scale, shape)

    m3, m2 = (nt, nz, ny, nx), (nt, ny, nx)
    rain = np.cumsum(f(0.0, 2.0, m2), axis=0)  # accumulated, mm
    data = {
        "Times": (("Time",), np.array(times, dtype="S19")),
        "XTIME": (("Time",), np.asarray(minutes, dtype=np.float32)),
        "ZNU": (("Time", "bottom_top"), np.tile([0.99, 0.95, 0.85][:nz], (nt, 1))),
        "P_TOP": (("Time",), np.full(nt, 5000.0, dtype=np.float32)),
        "P": (mass, f(-500.0, 1000.0, m3)),
        "PB": (mass, np.broadcast_to(np.array([95000.0, 90000.0, 80000.0][:nz])[:, None, None], m3).astype(np.float32)),
        "T": (mass, f(-10.0, 20.0, m3)),
        "QVAPOR": (mass, f(0.0, 0.01, m3)),
        "U": (("Time", "bottom_top", "south_north", "west_east_stag"), f(-10.0, 20.0, (nt, nz, ny, nx + 1))),
        "V": (("Time", "bottom_top", "south_north_stag", "west_east"), f(-10.0, 20.0, (nt, nz, ny + 1, nx))),
        "W": (("Time", "bottom_top_stag", "south_north", "west_east"), f(-1.0, 2.0, (nt, nz + 1, ny, nx))),
        "HGT": (flat, f(1000.0, 2000.0, m2)),
        "PSFC": (flat, f(80000.0, 20000.0, m2)),
        "RAINC": (flat, 0.3 * rain),
        "RAINNC": (flat, 0.7 * rain),
        "PBLH": (flat, f(100.0, 2000.0, m2)),
        "HFX": (flat, f(-50.0, 300.0, m2)),
        "T2": (flat, f(280.0, 20.0, m2)),
        "AVGFLX_RUM": (("Time", "bottom_top", "south_north", "west_east_stag"), f(-1e5, 2e5, (nt, nz, ny, nx + 1))),
        "AVGFLX_RVM": (("Time", "bottom_top", "south_north_stag", "west_east"), f(-1e5, 2e5, (nt, nz, ny + 1, nx))),
        "AVGFLX_WWM": (("Time", "bottom_top_stag", "south_north", "west_east"), f(-1e3, 2e3, (nt, nz + 1, ny, nx))),
        "MUU": (("Time", "south_north", "west_east_stag"), f(7e4, 2e4, (nt, ny, nx + 1))),
        "MUV": (("Time", "south_north_stag", "west_east"), f(7e4, 2e4, (nt, ny + 1, nx))),
        "MAPFAC_M": (flat, f(0.99, 0.02, m2)),
        "MAPFAC_U": (("Time", "south_north", "west_east_stag"), f(0.99, 0.02, (nt, ny, nx + 1))),
        "MAPFAC_V": (("Time", "south_north_stag", "west_east"), f(0.99, 0.02, (nt, ny + 1, nx))),
        "TKE_PBL": (("Time", "bottom_top_stag", "south_north", "west_east"), f(0.1, 3.0, (nt, nz + 1, ny, nx))),
    }  # fmt: skip
    return xr.Dataset(
        {name: (dims, np.asarray(values)) for name, (dims, values) in data.items()},
        attrs={**WRF_ATTRS, **(attrs or {})},
    )


class TestFromWrf:
    def test_layout(self):
        wrf = wrf_output()
        ds = from_wrf(wrf)
        assert ds.attrs["source"] == "AWRF"
        assert ds.attrs["vertical_flag"] == 1
        assert ds["TEMP"].dims == ("time", "level", "y", "x")
        assert ds["PRSS"].dims == ("time", "y", "x")
        axis = ds.arl.vertical_axis
        assert isinstance(axis, arlmet.SigmaAxis)
        assert axis.levels.tolist() == [1.0, 0.99, 0.95, 0.85]
        assert axis.offset == 50.0  # P_TOP in hPa
        assert ds["forecast_hour"].values.tolist() == [6, 7, 8]
        assert ds.indexes["time"][0] == pd.Timestamp("2013-06-30 00:00")
        assert set(ds.data_vars) == {
            "SHGT", "PRSS", "TPP1", "PBLH", "SHTF", "T02M",
            "PRES", "TEMP", "UWND", "VWND", "WWND", "SPHU",
        }  # fmt: skip
        assert ds["WWND"].attrs == {"units": "hPa s-1", "diff": "DIFW"}
        assert ds["TPP1"].attrs == {"units": "m", "diff": "DIFR"}

    def test_grid_as_setmap(self):
        grid = from_wrf(wrf_output()).arl.grid
        proj = grid.projection
        assert (grid.nx, grid.ny) == (25, 20)
        assert proj.cone_angle == pytest.approx(45.6897, abs=1e-4)
        assert proj.pole_lat == proj.cone_angle
        assert (proj.pole_lon, proj.tangent_lat, proj.tangent_lon) == (
            -111.0,
            30.0,
            -111.0,
        )
        assert proj.grid_size == 12.0
        assert (proj.sync_x, proj.sync_y) == (13.0, 10.5)  # the domain's center
        assert (proj.sync_lat, proj.sync_lon) == (40.0, -111.0)

    def test_fields_as_arw2arl(self):
        wrf = wrf_output()
        ds = from_wrf(wrf)
        pressure = wrf["P"].values + wrf["PB"].values
        temperature = (wrf["T"].values + 300.0) * (pressure / 1e5) ** (287.04 / 1004.0)
        np.testing.assert_allclose(ds["PRES"].values, pressure / 100, rtol=1e-6)
        np.testing.assert_allclose(ds["TEMP"].values, temperature, rtol=1e-6)
        # Staggered winds keep their west and south faces; W the bottom of each layer.
        np.testing.assert_array_equal(ds["UWND"].values, wrf["U"].values[..., :-1])
        np.testing.assert_array_equal(ds["VWND"].values, wrf["V"].values[:, :, :-1])
        omega = (
            -wrf["W"].values[:, :-1] * 9.81 * pressure * 0.01
            / (287.04 * temperature * (1 + 0.6077 * wrf["QVAPOR"].values))
        )  # fmt: skip
        np.testing.assert_allclose(ds["WWND"].values, omega, rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(
            ds["PRSS"].values, wrf["PSFC"].values / 100, rtol=1e-6
        )

    def test_a_half_hour_forecast_hour_rounds_up_as_arw2arl_does(self):
        # arw2arl takes NINT(minutes / 60), which rounds a half hour up.
        ds = from_wrf(wrf_output(minutes=(0.0, 30.0, 90.0, 150.0, 210.0)))
        assert ds["forecast_hour"].values.tolist() == [0, 1, 2, 3, 4]

    def test_precipitation_since_the_step_before(self):
        wrf = wrf_output(minutes=(360.0, 390.0, 420.0))  # every 30 minutes
        ds = from_wrf(wrf)
        rain = (wrf["RAINC"] + wrf["RAINNC"]).values * 0.001
        assert np.isnan(ds["TPP1"].isel(time=0).values).all()  # run began earlier
        np.testing.assert_allclose(
            ds["TPP1"].isel(time=slice(1, None)).values,
            np.diff(rain, axis=0),  # not scaled to one hour (#384)
            rtol=1e-5,
            atol=1e-9,
        )

    def test_precipitation_adds_back_the_buckets_that_emptied(self):
        # bucket_mm: RAINNC wraps at BUCKET_MM and I_RAINNC counts the wraps (#438).
        wrf = wrf_output(attrs={"BUCKET_MM": 100.0})
        total = np.array([95.0, 98.0, 103.0])  # mm since the start, 1 h apart
        shape = wrf["RAINNC"].shape
        wrf["RAINC"][:] = 0.0
        wrf["RAINNC"].values[:] = (total % 100.0)[:, None, None] * np.ones(shape[1:])
        wrf["I_RAINC"] = xr.zeros_like(wrf["RAINC"], dtype=np.int32)
        wrf["I_RAINNC"] = (
            ("Time", "south_north", "west_east"),
            (total // 100.0)[:, None, None] * np.ones(shape[1:], np.int32),
        )
        tpp = from_wrf(wrf)["TPP1"].isel(x=0, y=0).values
        np.testing.assert_allclose(tpp[1:], [0.003, 0.005], rtol=1e-5)

    @pytest.mark.parametrize("missing", ["I_RAINC", "I_RAINNC"])
    def test_a_bucket_run_without_its_bucket_counts_is_refused(self, missing):
        # Without I_RAINNC the wrapped RAINNC would give a negative TPP1 (#493).
        wrf = wrf_output(attrs={"BUCKET_MM": 100.0})
        wrf["RAINC"][:] = 0.0
        wrf["RAINNC"].values[:] = (np.array([95.0, 98.0, 103.0]) % 100)[:, None, None]
        for name in ("I_RAINC", "I_RAINNC"):
            if name != missing:
                wrf[name] = xr.zeros_like(wrf["RAINC"], dtype=np.int32)
        with pytest.raises(ValueError, match=f"needs {missing}"):
            from_wrf(wrf)

    def test_two_runs_joined_along_time_are_refused(self):
        wrf = wrf_output()
        wrf["XTIME"].values[:] = [1500.0, 1560.0, 360.0]  # the second run restarts
        with pytest.raises(ValueError, match="more than one run"):
            from_wrf(wrf)

    def test_precipitation_is_zero_at_the_runs_start(self):
        ds = from_wrf(wrf_output(minutes=(0.0, 60.0, 120.0)))
        assert (ds["TPP1"].isel(time=0).values == 0).all()
        assert np.isfinite(ds["TPP1"].values).all()

    def test_precipitation_missing_before_a_later_start_is_written_missing(
        self, tmp_path
    ):
        dest = tmp_path / "wrf.arl"
        arlmet.write_dataset(from_wrf(wrf_output()), dest)  # starts at minute 360
        with arlmet.File(dest) as met:
            first, second = (met[t][(0, "TPP1")] for t in met.times[:2])
            assert first.header.forecast < 0  # flagged missing, which HYSPLIT skips
            assert second.header.forecast >= 0
        back = arlmet.open_dataset(dest)
        assert np.isnan(back["TPP1"].isel(time=0).values).all()
        assert np.isfinite(back["TPP1"].isel(time=slice(1, None)).values).all()

    def test_written_file_reads_back(self, tmp_path):
        ds = from_wrf(wrf_output())
        dest = tmp_path / "wrf.arl"
        arlmet.write_dataset(ds, dest)
        with arlmet.File(dest) as met:
            assert met.source == "AWRF"
            assert met.grid == ds.arl.grid
            assert met.vertical_axis == ds.arl.vertical_axis
            records = met[met.times[1]]
            assert [d.variable for d in records[(1, "WWND")].diffs] == ["DIFW"]
            assert [d.variable for d in records[(0, "TPP1")].diffs] == ["DIFR"]
        back = arlmet.open_dataset(dest)
        span = float(ds["TEMP"].max() - ds["TEMP"].min())
        np.testing.assert_allclose(
            back["TEMP"].values, ds["TEMP"].values, atol=1e-3 * span
        )

    def test_hybrid_coordinate_is_flag_5(self):
        ds = from_wrf(wrf_output(attrs={"HYBRID_OPT": 2}))
        assert ds.attrs["vertical_flag"] == 5
        assert isinstance(ds.arl.vertical_axis, arlmet.WrfAxis)

    def test_one_time_step_and_decoded_xtime(self):
        wrf = wrf_output().isel(Time=1)
        start = pd.Timestamp("2013-06-29 18:00")
        wrf["XTIME"] = start + pd.Timedelta(minutes=420)  # as xarray decodes it
        ds = from_wrf(wrf)
        assert ds.sizes["time"] == 1
        assert ds["forecast_hour"].values.tolist() == [7]

    def test_restart_segment_counts_from_the_simulation_start(self):
        # The segment starts 6 h into the run: START_DATE is the segment's own
        # start, SIMULATION_START_DATE the run's, and the decoded XTIME has no
        # numbers left, so the hours come from the attribute.
        raw = wrf_output(
            attrs={
                "START_DATE": "2013-06-30_00:00:00",
                "SIMULATION_START_DATE": "2013-06-29_18:00:00",
            }
        )
        raw["XTIME"].attrs["units"] = "minutes since 2013-06-29 18:00:00"
        ds = from_wrf(xr.decode_cf(raw))
        assert ds["forecast_hour"].values.tolist() == [6, 7, 8]
        assert ds["TPP1"].isel(time=0).isnull().all()
        assert ds["TPP1"].isel(time=slice(1, None)).notnull().all()

    def test_forecast_hour_of_a_long_run_is_capped_at_999(self, tmp_path):
        # Day 42 of a continuous run is hour 1000; the index record holds 999.
        ds = from_wrf(wrf_output(minutes=(60000.0, 60060.0)))
        assert ds["forecast_hour"].values.tolist() == [999, 999]
        arlmet.write_dataset(ds, tmp_path / "long.arl")

    def test_polar_stereographic_and_mercator(self):
        polar = from_wrf(wrf_output(attrs={"MAP_PROJ": 2, "TRUELAT2": 30.0}))
        assert polar.arl.grid.projection.cone_angle == 90.0
        mercator = from_wrf(wrf_output(attrs={"MAP_PROJ": 3}))
        assert mercator.arl.grid.projection.cone_angle == 0.0

    @pytest.mark.parametrize(
        ("attrs", "match"),
        [
            ({"MAP_PROJ": 6}, "MAP_PROJ 6 is not converted"),
            ({"MAP_PROJ": 2}, "TRUELAT1 equal to TRUELAT2"),
        ],
    )
    def test_unsupported_grids_raise(self, attrs, match):
        with pytest.raises(ValueError, match=match):
            from_wrf(wrf_output(attrs=attrs))

    def test_missing_variables_raise(self):
        with pytest.raises(ValueError, match="lacks PB, W"):
            from_wrf(wrf_output().drop_vars(["PB", "W"]))

    def test_averaged_winds_as_arw2arl_c2(self):
        wrf = wrf_output().assign(ZNT=wrf_output()["HGT"] * 0 + 0.1)
        ds = from_wrf(wrf, winds="averaged")
        # The mass-coupled averages as stored, at the faces of each cell.
        np.testing.assert_array_equal(
            ds["UWND"].values, wrf["AVGFLX_RUM"].values[..., :-1]
        )
        np.testing.assert_array_equal(
            ds["VWND"].values, wrf["AVGFLX_RVM"].values[:, :, :-1]
        )
        np.testing.assert_array_equal(
            ds["WWND"].values, wrf["AVGFLX_WWM"].values[:, :-1]
        )
        assert ds["UWND"].attrs["units"] == "Pa m s-1"
        assert "UWND * MSFU / MUU0" in ds["UWND"].attrs["description"]
        assert ds["WWND"].attrs.keys() == {"units", "description"}  # no DIFW
        assert ds["WWND"].attrs["units"] == "Pa s-1"
        np.testing.assert_array_equal(ds["MUU0"].values, wrf["MUU"].values[..., :-1])
        np.testing.assert_array_equal(ds["MUV0"].values, wrf["MUV"].values[:, :-1])
        np.testing.assert_array_equal(ds["MSFT"].values, wrf["MAPFAC_M"].values)
        np.testing.assert_array_equal(
            ds["MSFU"].values, wrf["MAPFAC_U"].values[..., :-1]
        )
        np.testing.assert_array_equal(ds["MSFV"].values, wrf["MAPFAC_V"].values[:, :-1])
        np.testing.assert_array_equal(ds["RGHS"].values, wrf["ZNT"].values)
        # Temperature, pressure and precipitation as with instantaneous winds.
        instant = from_wrf(wrf)
        for name in ("TEMP", "PRES", "TPP1", "SPHU"):
            xr.testing.assert_identical(ds[name], instant[name])

    def test_averaged_file_reads_as_mass_coupled(self, tmp_path):
        ds = from_wrf(wrf_output(), winds="averaged")
        assert "RGHS" not in ds  # this run has no ZNT
        dest = tmp_path / "wrf-avg.arl"
        arlmet.write_dataset(ds, dest)
        back = arlmet.open_dataset(dest)
        assert "MUU0" in back["UWND"].attrs["description"]

    def test_averaged_winds_sample_as_the_winds_they_couple(self, tmp_path):
        # Coupled winds built from U, V and the omega of the instantaneous file
        # decouple, in sample_points as in HYSPLIT, to the same winds.
        wrf = wrf_output()
        instantaneous = from_wrf(wrf)
        nz = wrf.sizes["bottom_top"]
        wrf["AVGFLX_RUM"] = wrf["U"] * wrf["MUU"] / wrf["MAPFAC_U"]
        wrf["AVGFLX_RVM"] = wrf["V"] * wrf["MUV"] / wrf["MAPFAC_V"]
        wwm = wrf["AVGFLX_WWM"].values.copy()
        omega = instantaneous["WWND"].values  # hPa s-1
        wwm[:, :nz] = omega * 100.0 / wrf["MAPFAC_M"].values[:, None]
        wrf["AVGFLX_WWM"] = (wrf["AVGFLX_WWM"].dims, wwm)
        paths = tmp_path / "instantaneous.arl", tmp_path / "averaged.arl"
        arlmet.write_dataset(instantaneous, paths[0])
        arlmet.write_dataset(from_wrf(wrf, winds="averaged"), paths[1])

        j, i = np.meshgrid([4, 9, 15], [5, 12, 19], indexing="ij")
        points = pd.DataFrame(
            {
                "lon": instantaneous["lon"].values[j, i].ravel(),
                "lat": instantaneous["lat"].values[j, i].ravel(),
                "z": 2.0,
            }
        )
        time = instantaneous["time"].values[1]
        names = ["UWND", "VWND", "WWND"]
        expected, got = (
            arlmet.sample_points(path, points, names, time=time, z_kind="native")
            for path in paths
        )
        for name in names:
            span = float(np.ptp(instantaneous[name].values))
            np.testing.assert_allclose(got[name], expected[name], atol=2e-3 * span)

    def test_averaged_winds_need_their_fields(self):
        with pytest.raises(ValueError, match="lacks AVGFLX_WWM, MUU"):
            from_wrf(wrf_output().drop_vars(["AVGFLX_WWM", "MUU"]), winds="averaged")

    def test_unknown_winds_raise(self):
        with pytest.raises(ValueError, match="winds must be"):
            from_wrf(wrf_output(), winds="mean")  # pyrefly: ignore[bad-argument-type]

    @pytest.mark.parametrize("winds", ["instantaneous", "averaged"])
    def test_tke_as_arw2arl_c3(self, winds):
        # TKE_PBL on the layer interfaces: the bottom of each layer, no DIFT.
        wrf = wrf_output()
        ds = from_wrf(wrf, winds=winds, tke="TKE_PBL")
        np.testing.assert_array_equal(ds["TKEN"].values, wrf["TKE_PBL"].values[:, :-1])
        assert ds["TKEN"].dims == ("time", "level", "y", "x")
        assert ds["TKEN"].attrs == {"units": "m2 s-2"}
        xr.testing.assert_identical(ds.drop_vars("TKEN"), from_wrf(wrf, winds=winds))

    def test_tke_on_half_levels_is_tkeu(self):
        wrf = wrf_output()
        wrf["QKE"] = 2.0 * wrf["T"] ** 2  # MYNN's twice-TKE, on the half levels
        ds = from_wrf(wrf.assign(TKE=wrf["QKE"] / 2), tke="TKE")
        assert "TKEN" not in ds
        np.testing.assert_allclose(ds["TKEU"].values, wrf["T"].values ** 2, rtol=1e-6)

    def test_tke_written_on_every_level(self, tmp_path):
        dest = arlmet.write_dataset(
            from_wrf(wrf_output(), tke="TKE_PBL"), tmp_path / "t.arl"
        )
        with arlmet.File(dest) as met:
            records = met[met.times[0]]
            assert [lev for lev in range(5) if (lev, "TKEN") in records] == [1, 2, 3]

    @pytest.mark.parametrize(
        ("tke", "match"),
        [("TKE_MYJ", "lacks TKE_MYJ"), ("HGT", "HGT is not on model levels")],
    )
    def test_tke_must_be_a_model_level_field(self, tke, match):
        with pytest.raises(ValueError, match=match):
            from_wrf(wrf_output(), tke=tke)


# ---- ICON on a regular lat/lon grid, one cfgrib Dataset per DWD file -------

ICON_LATS = np.arange(44.0, 50.0 + 0.01, 0.25)  # south to north, as DWD stores them
ICON_LONS = np.arange(-3.0, 3.0 + 0.01, 0.25)
ICON_PRESSURES = (1000.0, 850.0, 500.0)
ICON_START = pd.Timestamp("2026-11-06 00:00")
#: Made-up hourly means and totals (hour 1, 2, ...) the files' running ones come from.
ICON_RATES = {
    "avg_slhtf": [-40.0, -30.0, -20.0, -10.0, 0.0, 10.0],
    "avg_ishf": [5.0, -5.0, 15.0, 25.0, 35.0, 45.0],
    "ASWDIR_S": [0.0, 10.0, 50.0, 100.0, 200.0, 300.0],
    "ASWDIFD_S": [0.0, 5.0, 20.0, 40.0, 60.0, 80.0],
    "AUMFL_S": [0.1, 0.2, 0.3, 0.2, 0.1, 0.0],
    "AVMFL_S": [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4],
    "tp": [1.0, 0.0, 2.0, 0.5, 0.0, 3.0],  # kg m-2 in each hour
}


#: The running means and totals vary over the grid as this pattern (mean 1), so
#: that they pack as real fields do (a constant field below 1/127 reads as 0).
_ny, _nx = len(ICON_LATS), len(ICON_LONS)
ICON_PATTERN = (
    1.0
    + 0.5
    * np.sin(np.linspace(0.0, 2.0 * np.pi, _nx))[None, :]
    * np.cos(np.linspace(0.0, np.pi, _ny))[:, None]
).astype(np.float32)
ICON_PATTERN /= ICON_PATTERN.mean()


def _icon_cube(name, values, start, step, level_coord, *, step_type="instant"):
    """The cfgrib Dataset of one DWD file: one variable, one level, one step."""
    step = pd.Timedelta(hours=step)
    type_of_level, level = level_coord
    coords = {
        "time": start,
        "step": step,
        "valid_time": start + step,
        "latitude": ICON_LATS,
        "longitude": ICON_LONS,
    }
    if type_of_level is not None:
        coords[type_of_level] = float(level)
    attrs = {"GRIB_typeOfLevel": type_of_level, "GRIB_stepType": step_type}
    data = (("latitude", "longitude"), np.asarray(values, dtype=np.float32), attrs)
    return xr.Dataset({name: data}, coords=coords)


def _running(name, step):
    """The file's value: the mean or total of ICON_RATES from the forecast start."""
    rates = ICON_RATES[name][:step]
    total = float(np.sum(rates))
    return total if name == "tp" or step == 0 else total / step


def icon_files(steps=(0, 1, 2, 3), *, start=ICON_START, seed=0, levels=ICON_PRESSURES):
    """Made-up Datasets of DWD's ICON-EU files of one forecast, as cfgrib reads them."""
    rng = np.random.default_rng(seed)
    shape = (len(ICON_LATS), len(ICON_LONS))

    def f(base, scale):
        return _field(rng, base, scale, shape)

    cubes = [_icon_cube("HSURF", f(0.0, 2000.0), start, 0, (None, 0.0))]
    for step in steps:
        for p in levels:
            level = ("isobaricInhPa", p)
            height = 44330.0 * (1.0 - (p / 1013.25) ** 0.19)
            for name, values in {
                "z": f(9.80665 * height, 500.0),
                "t": f(220.0 + 0.06 * p, 10.0),
                "u": f(-10.0, 20.0),
                "v": f(-10.0, 20.0),
                "w": f(-0.5, 1.0),
                "r": f(10.0, 80.0),
            }.items():
                cubes.append(_icon_cube(name, values, start, step, level))
        surface, two, ten = (
            ("surface", 0.0),
            ("heightAboveGround", 2.0),
            (
                "heightAboveGround",
                10.0,
            ),
        )
        for name, values, level in [
            ("sp", f(8.0e4, 2.0e4), surface),
            ("prmsl", f(1.0e5, 3.0e3), ("meanSea", 0.0)),
            ("T_G", f(270.0, 30.0), surface),
            ("t2m", f(270.0, 30.0), two),
            ("r2", f(20.0, 70.0), two),
            ("u10", f(-5.0, 10.0), ten),
            ("v10", f(-5.0, 10.0), ten),
            ("CLCT", f(0.0, 100.0), surface),
            ("CAPE_ML", f(0.0, 500.0), (None, 0.0)),
            ("CIN_ML", f(0.0, 100.0), (None, 0.0)),
            ("mld", f(50.0, 1500.0), surface),
            ("fsr", f(0.01, 1.0), surface),
        ]:
            cubes.append(_icon_cube(name, values, start, step, level))
        for name in ICON_RATES:
            step_type = "accum" if name == "tp" else "avg"
            cubes.append(
                _icon_cube(
                    name,
                    _running(name, step) * ICON_PATTERN,
                    start,
                    step,
                    surface,
                    step_type=step_type,
                )
            )
    return cubes


class TestFromIcon:
    def test_pressure_levels_from_the_ground_up(self):
        files = icon_files()
        ds = from_icon(files)
        assert ds.attrs["source"] == "ICON"
        assert ds.attrs["vertical_flag"] == 2
        assert ds.sizes == {"time": 4, "level": 3, "lat": 25, "lon": 25}
        assert ds["pressure"].values.tolist() == [1000.0, 850.0, 500.0]
        assert ds["forecast_hour"].values.tolist() == [0, 1, 2, 3]
        np.testing.assert_array_equal(
            ds["time"].values, (ICON_START + pd.to_timedelta([0, 1, 2, 3], "h")).values
        )
        z500 = next(
            c["z"]
            for c in files
            if "z" in c and c["isobaricInhPa"] == 500.0 and c["step"] == pd.Timedelta(0)
        )
        np.testing.assert_allclose(
            ds["HGTS"].isel(time=0, level=2).values, z500.values / 9.80665, rtol=1e-6
        )
        assert ds["WWND"].attrs == {"units": "hPa s-1"}
        assert ds["HGTS"].attrs == {"units": "m"}

    def test_means_and_totals_since_the_step_before(self):
        ds = from_icon(icon_files())
        for arl, name, sign in [
            ("LHTF", "avg_slhtf", -1.0),
            ("SHTF", "avg_ishf", -1.0),
            ("UMOF", "AUMFL_S", 1.0),
            ("VMOF", "AVMFL_S", 1.0),
            ("TPP1", "tp", 0.001),
        ]:
            got = ds[arl].mean(["lat", "lon"]).values
            assert np.isnan(got[0])  # step 0 has no interval
            np.testing.assert_allclose(
                got[1:], sign * np.array(ICON_RATES[name][:3]), atol=1e-5, err_msg=arl
            )
        dswf = np.add(ICON_RATES["ASWDIR_S"], ICON_RATES["ASWDIFD_S"])[:3]
        np.testing.assert_allclose(
            ds["DSWF"].mean(["lat", "lon"]).values[1:], dswf, atol=1e-4
        )
        assert ds["TPP1"].attrs == {"units": "m"}

    def test_steps_three_hours_apart(self):
        ds = from_icon(icon_files(steps=(0, 3, 6)))
        tp = ICON_RATES["tp"]
        lhf = ICON_RATES["avg_slhtf"]
        # The total of each 3 hours: HYSPLIT divides it by the 180 minutes (#384).
        np.testing.assert_allclose(
            ds["TPP1"].mean(["lat", "lon"]).values[1:],
            [0.001 * sum(tp[:3]), 0.001 * sum(tp[3:6])],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            ds["LHTF"].mean(["lat", "lon"]).values[1:],
            [-np.mean(lhf[:3]), -np.mean(lhf[3:6])],
            atol=1e-4,
        )

    def test_the_first_step_is_kept_when_it_follows_the_forecast_start(self):
        # Steps 1, 2, 3 (and 3, 6): the first interval is the one from the start.
        tp = ICON_RATES["tp"]
        ds = from_icon(icon_files(steps=(1, 2, 3)))
        np.testing.assert_allclose(
            ds["TPP1"].mean(["lat", "lon"]).values, 0.001 * np.array(tp[:3]), atol=1e-6
        )
        ds = from_icon(icon_files(steps=(3, 6)))
        np.testing.assert_allclose(
            ds["TPP1"].mean(["lat", "lon"]).values,
            0.001 * np.array([sum(tp[:3]), sum(tp[3:6])]),
            atol=1e-6,
        )

    def test_a_forecast_converted_in_pieces_misses_the_first_step_of_each_piece(self):
        # The rain before the first file is not the first step's: no value (#492).
        tp = np.asarray(ICON_RATES["tp"]) * 0.001
        second = from_icon(icon_files(steps=(4, 5, 6)))
        np.testing.assert_allclose(
            second["TPP1"].mean(["lat", "lon"]).values[1:], tp[4:6], atol=1e-6
        )
        assert np.isnan(second["TPP1"].isel(time=0)).all()
        assert np.isnan(second["LHTF"].isel(time=0)).all()

    def test_a_missing_file_leaves_the_rain_missing_not_in_the_wrong_hour(self):
        # TOT_PREC missing at step 1 only: step 2's total would span two hours (#439).
        files = [
            c
            for c in icon_files()
            if not ("tp" in c and c["step"] == pd.Timedelta("1h"))
        ]
        ds = from_icon(files)
        tpp = ds["TPP1"].mean(["lat", "lon"]).values
        assert np.isnan(tpp[:3]).all()
        np.testing.assert_allclose(tpp[3], 0.001 * ICON_RATES["tp"][2], atol=1e-6)

    def test_two_forecasts_join_with_the_shorter_step(self):
        earlier = icon_files(steps=range(7), seed=1)
        later = icon_files(
            steps=range(4), start=ICON_START + pd.Timedelta("6h"), seed=2
        )
        ds = from_icon(earlier + later)
        assert ds.sizes["time"] == 10
        assert ds["forecast_hour"].values.tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
        six = ds.isel(time=6)
        later_t = next(
            c["t"]
            for c in later
            if "t" in c
            and c["isobaricInhPa"] == 1000.0
            and c["step"] == pd.Timedelta(0)
        )
        np.testing.assert_allclose(six["TEMP"].isel(level=0).values, later_t.values)
        # The later forecast's step 0 has no interval: the earlier's 6-hour step gives it.
        np.testing.assert_allclose(
            float(six["LHTF"].mean()), -ICON_RATES["avg_slhtf"][5], atol=1e-4
        )
        assert np.isnan(ds["LHTF"].isel(time=0)).all()

    def test_terrain_height_at_every_time(self):
        files = icon_files()
        ds = from_icon(files)
        hsurf = next(c["HSURF"] for c in files if "HSURF" in c)
        for time in range(4):
            np.testing.assert_array_equal(
                ds["SHGT"].isel(time=time).values, hsurf.values
            )

    def test_writes_and_reads_back(self, tmp_path):
        ds = from_icon(icon_files())
        dest = tmp_path / "icon.arl"
        arlmet.write_dataset(ds, dest)
        back = arlmet.open_dataset(dest)
        assert back.attrs["source"] == "ICON"
        for name in ("TEMP", "HGTS", "PRSS", "TPP1", "DSWF", "SHGT"):
            want = ds[name].values
            span = float(np.nanmax(want) - np.nanmin(want)) or 1.0
            np.testing.assert_allclose(
                back[name].values, want, atol=2e-3 * span, err_msg=name
            )

    def test_a_dataset_with_several_levels(self):
        files = icon_files()
        stacked = [
            xr.concat(
                [c for c in files if "t" in c and c["step"] == step],
                dim="isobaricInhPa",
            )
            for step in pd.to_timedelta([0, 1, 2, 3], "h")
        ]
        rest = [c for c in files if "t" not in c]
        a, b = from_icon(files), from_icon(stacked + rest)
        np.testing.assert_array_equal(a["TEMP"].values, b["TEMP"].values)

    def test_dwd_names_read_as_ecmwf_names(self):
        renames = {"avg_slhtf": "ALHFL_S", "tp": "TOT_PREC", "sp": "PS", "mld": "MH"}
        files = [
            c.rename({k: v for k, v in renames.items() if k in c}) for c in icon_files()
        ]
        a, b = from_icon(icon_files()), from_icon(files)
        for name in ("LHTF", "TPP1", "PRSS", "PBLH"):
            np.testing.assert_array_equal(a[name].values, b[name].values)

    def test_a_field_given_twice_raises(self):
        files = icon_files()
        with pytest.raises(ValueError, match="given twice"):
            from_icon([*files, files[1]])

    def test_different_levels_raise(self):
        second = icon_files(steps=(1,), levels=(1000.0, 850.0))
        files = icon_files(steps=(0,)) + [c for c in second if "HSURF" not in c]
        with pytest.raises(ValueError, match="different grids or pressure levels"):
            from_icon(files)

    def test_no_pressure_levels_raise(self):
        files = [c for c in icon_files() if "isobaricInhPa" not in c.coords]
        with pytest.raises(ValueError, match="pressure-level fields"):
            from_icon(files)

    def test_a_dataset_without_its_times_raises(self):
        cube = icon_files(steps=(0,))[1].drop_vars("step")
        with pytest.raises(ValueError, match="scalar 'time'"):
            from_icon([cube])


@pytest.mark.parametrize(
    "convert, match",
    [
        (
            lambda: from_era5("era5.nc", era5_single_levels()),
            "must be an xarray.Dataset",
        ),
        (lambda: from_flex_extract(["EA23053118"]), "takes xarray.Datasets"),
        (lambda: from_gfs(["gdas.t00z.pgrb2.1p00.f000"]), "takes xarray.Datasets"),
        (lambda: from_wrf("wrfout_d01"), "takes an xarray.Dataset"),
        (lambda: from_icon(["icon.grib2"]), "takes xarray.Datasets"),
    ],
    ids=["era5", "flex_extract", "gfs", "wrf", "icon"],
)
def test_not_a_dataset_raises(convert, match):
    with pytest.raises(TypeError, match=match):
        convert()


class TestSortedWithoutCopy:
    """A reversed axis is turned with a view; only a mixed one is sorted (a copy)."""

    def test_in_order_reversed_and_mixed(self):
        from arlmet.converters._common import _sorted

        values = np.arange(12.0).reshape(4, 3)
        ds = xr.Dataset(
            {"f": (("lat", "lon"), values)}, coords={"lat": [3.0, 2.0, 1.0, 0.0]}
        )

        turned = _sorted(ds, "lat")
        assert turned["lat"].values.tolist() == [0.0, 1.0, 2.0, 3.0]
        assert np.shares_memory(turned["f"].values, values)
        np.testing.assert_array_equal(turned["f"].values, values[::-1])

        assert _sorted(ds, "lat", ascending=False) is ds

        mixed = ds.assign_coords(lat=[2.0, 0.0, 3.0, 1.0])
        np.testing.assert_array_equal(
            _sorted(mixed, "lat")["f"].values, mixed.sortby("lat")["f"].values
        )


def test_a_missing_time_step_keeps_the_fields_dtype():
    from arlmet.converters._common import stack_times

    times = pd.date_range("2024-07-18", periods=2, freq="h")
    field = xr.DataArray(np.ones((2, 2), "float32"), dims=("lat", "lon"))

    stacked = stack_times({(times[1], "TEMP"): field}, times)

    assert stacked["TEMP"].dtype == np.float32
    assert np.isnan(stacked["TEMP"].isel(time=0)).all()


CONVERTERS = {
    "era5": lambda: from_era5(era5_pressure_levels(), era5_single_levels()),
    "era5-model-levels": lambda: from_era5(era5_model_levels(), era5_single_levels()),
    "flex_extract": lambda: from_flex_extract(
        [d for i, t in enumerate(FE_TIMES) for d in flex_extract_file(t, seed=i)]
    ),
    "gfs": lambda: from_gfs(gfs_file("2025-09-01 00:00", 0)),
    "icon": lambda: from_icon(icon_files()),
    "wrf": lambda: from_wrf(wrf_output()),
    "wrf-averaged": lambda: from_wrf(wrf_output(), winds="averaged"),
    "wrf-tke": lambda: from_wrf(wrf_output(), tke="TKE_PBL"),
}


@pytest.mark.parametrize("name", CONVERTERS)
def test_converter_output_is_what_open_dataset_reads_back(name, tmp_path):
    # One layout: what a converter returns is what open_dataset returns for
    # the file it writes, but for the units (ARL files store none).
    ds = CONVERTERS[name]()
    back = arlmet.open_dataset(arlmet.write_dataset(ds, tmp_path / f"{name}.arl"))
    xr.testing.assert_identical(ds.coords.to_dataset(), back.coords.to_dataset())
    assert ds.attrs == back.attrs
    assert list(ds.data_vars) and set(ds.data_vars) == set(back.data_vars)
    for var in ds.data_vars:
        attrs = {k: v for k, v in ds[var].attrs.items() if k != "units"}
        assert (ds[var].dims, ds[var].dtype, attrs) == (
            back[var].dims,
            back[var].dtype,
            back[var].attrs,
        ), var


@pytest.mark.parametrize(
    "func", [from_era5, from_flex_extract, from_gfs, from_icon, from_wrf]
)
def test_docstring_tables_have_no_row_without_an_arl_name(func):
    # In an RST simple table a line starting in the first column is a new row,
    # so a name continued on the next line renders as a row with no ARL name.
    tree = docutils.core.publish_doctree(
        inspect.getdoc(func), settings_overrides={"report_level": 5}
    )
    rows = [
        [entry.astext() for entry in row.findall(nodes.entry)]
        for row in tree.findall(nodes.row)
    ]
    assert rows and all(row[1] for row in rows), [r for r in rows if not r[1]]
