"""Tests for dataset reading and low-level ARL plumbing."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.core import indexing

import arlmet
from arlmet import File, open_dataset, write_dataset
from arlmet._exceptions import ARLFormatWarning
from arlmet._indexrecord import _index_bytes
from arlmet._xarray._coords import _extract_dataset_vertical_axis, arl_dataset
from arlmet.packing import pack, unpack
from arlmet.record import IndexRecord
from arlmet.vertical import PressureAxis, SigmaAxis

from ._helpers import make_test_grid
from .test_vertical import _write_column_file


class TestWriter:
    def write_sample_file(self, path):
        grid = make_test_grid()
        vertical_axis = PressureAxis(levels=[0.0, 1000.0])

        prss0 = (
            1000.0
            + np.arange(grid.nx * grid.ny, dtype=np.float32).reshape(grid.ny, grid.nx)
            * 0.01
        )
        temp0 = (
            280.0
            + np.arange(grid.nx * grid.ny, dtype=np.float32).reshape(grid.ny, grid.nx)
            * 0.05
        )
        prss1 = prss0 + 1.0
        temp1 = temp0 + 2.0

        time0 = pd.Timestamp("2024-07-18 00:00")
        time1 = pd.Timestamp("2024-07-18 03:00")

        with File(
            path,
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=vertical_axis,
        ) as arl:
            rs0 = arl.create_recordset(time0)
            rs0.create_datarecord("PRSS", level=0, forecast=0, data=prss0)
            rs0.create_datarecord("TEMP", level=1, forecast=0, data=temp0)

            rs1 = arl.create_recordset(time1)
            rs1.create_datarecord("PRSS", level=0, forecast=3, data=prss1)
            rs1.create_datarecord("TEMP", level=1, forecast=3, data=temp1)

        return {
            "grid": grid,
            "vertical_axis": vertical_axis,
            "prss0": prss0,
            "temp0": temp0,
            "prss1": prss1,
            "temp1": temp1,
            "time0": time0,
            "time1": time1,
        }

    def write_surface_only_file(self, path):
        grid = make_test_grid()
        vertical_axis = PressureAxis(levels=[0.0])
        time0 = pd.Timestamp("2024-07-18 00:00")
        time1 = pd.Timestamp("2024-07-18 03:00")
        data0 = np.ones((grid.ny, grid.nx), dtype=np.float32)
        data1 = data0 + 1.0

        with File(
            path,
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=vertical_axis,
        ) as arl:
            rs0 = arl.create_recordset(time0, forecast=6)
            rs0.create_datarecord("PRSS", level=0, forecast=6, data=data0)

            rs1 = arl.create_recordset(time1, forecast=6)
            rs1.create_datarecord("PRSS", level=0, forecast=6, data=data1)

    def test_close_writes_index_and_data_records_roundtrip(self, tmp_path):
        path = tmp_path / "roundtrip.arl"
        sample = self.write_sample_file(path)
        grid = sample["grid"]
        prss0 = sample["prss0"]
        temp0 = sample["temp0"]
        prss1 = sample["prss1"]
        temp1 = sample["temp1"]
        time0 = sample["time0"]
        time1 = sample["time1"]

        with open(path, "rb") as handle:
            index0 = IndexRecord.from_position(handle, 0)

        assert index0.source == "TEST"
        assert index0.forecast == 0
        assert index0.vertical_flag == 2
        assert [lvl.height for lvl in index0.levels] == [0.0, 1000.0]
        assert [name for name, _ in index0.levels[0].variables] == ["PRSS"]
        assert [name for name, _ in index0.levels[1].variables] == ["TEMP"]

        reopened = File(path)
        assert reopened.source == "TEST"
        assert reopened.grid == grid
        assert reopened.vertical_axis.flag == 2
        assert reopened.vertical_axis.levels.tolist() == [0.0, 1000.0]
        assert reopened.times == [time0, time1]

        rs0 = reopened[time0]
        rs1 = reopened[time1]
        assert rs0.position == 0
        assert rs1.position == reopened.record_length * 3

        prss0_rt = rs0[(0, "PRSS")]
        temp0_rt = rs0[(1, "TEMP")]
        prss1_rt = rs1[(0, "PRSS")]
        temp1_rt = rs1[(1, "TEMP")]

        prss0_expected = unpack(*self._pack_args(prss0))
        temp0_expected = unpack(*self._pack_args(temp0))
        prss1_expected = unpack(*self._pack_args(prss1))
        temp1_expected = unpack(*self._pack_args(temp1))

        np.testing.assert_allclose(
            np.asarray(prss0_rt), prss0_expected, atol=prss0_rt.header.precision
        )
        np.testing.assert_allclose(
            np.asarray(temp0_rt), temp0_expected, atol=temp0_rt.header.precision
        )
        np.testing.assert_allclose(
            np.asarray(prss1_rt), prss1_expected, atol=prss1_rt.header.precision
        )
        np.testing.assert_allclose(
            np.asarray(temp1_rt), temp1_expected, atol=temp1_rt.header.precision
        )

        assert prss0_rt.verify_checksum()
        assert temp0_rt.verify_checksum()
        assert prss1_rt.verify_checksum()
        assert temp1_rt.verify_checksum()

    def test_open_dataset_preserves_forecast_metadata(self, tmp_path):
        source_path = tmp_path / "source.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)

        assert ds.attrs["source"] == "TEST"
        assert ds.arl.vertical_axis.flag == 2
        assert ds.arl.vertical_axis.levels.tolist() == [0.0, 1000.0]
        assert ds.arl.vertical_axis == _extract_dataset_vertical_axis(ds)
        assert "forecast_hour" in ds.coords
        assert "forecast_hour" not in ds.data_vars
        assert ds["forecast_hour"].dims == ("time",)
        np.testing.assert_array_equal(ds["forecast_hour"].values, [0, 3])
        assert (
            ds["forecast_hour"].attrs["long_name"] == "ARL index record forecast hour"
        )
        assert (
            "Individual variable record forecasts may differ"
            in ds["forecast_hour"].attrs["description"]
        )

    def test_open_dataset_handles_mixed_forecast_hours_within_recordset(self, tmp_path):
        """
        ``open_dataset`` reads a time step whose records differ in forecast hour.

        GDAS weekly files have them; opening one must not raise.
        """
        path = tmp_path / "mixed_forecast.arl"
        grid = make_test_grid()
        vertical_axis = PressureAxis(levels=[0.0, 1000.0])
        time0 = pd.Timestamp("2025-09-01 00:00")
        data = np.ones((grid.ny, grid.nx), dtype=np.float32)

        with File(
            path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
        ) as arl:
            rs = arl.create_recordset(time0, forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=data)
            rs.create_datarecord("TEMP", level=1, forecast=3, data=data)

        ds = open_dataset(path)

        assert "PRSS" in ds
        assert "TEMP" in ds
        np.testing.assert_array_equal(ds["forecast_hour"].values, [0])
        assert ds.sizes["time"] == 1
        assert ds.sizes["level"] == 1

    def test_write_dataset_writes_the_index_forecast_hour_into_every_record(
        self, tmp_path
    ):
        """
        A round trip writes the time step's forecast hour into every record.

        The Dataset keeps only the index record's hour, so TEMP's own hour (3)
        becomes the index record's (0).
        """
        path = tmp_path / "mixed_forecast.arl"
        written_path = tmp_path / "written.arl"
        grid = make_test_grid()
        vertical_axis = PressureAxis(levels=[0.0, 1000.0])
        data = np.ones((grid.ny, grid.nx), dtype=np.float32)

        with File(
            path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
        ) as arl:
            rs = arl.create_recordset(pd.Timestamp("2025-09-01 00:00"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=data)
            rs.create_datarecord("TEMP", level=1, forecast=3, data=data)

        write_dataset(open_dataset(path), written_path)

        with File(written_path) as reopened:
            rs = reopened[0]
            assert rs.forecast == 0
            assert [record.forecast for record in rs.records] == [0, 0]

    def test_forecast_hour_coordinate_survives_arithmetic(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)
        shifted = ds + 1.0

        np.testing.assert_array_equal(shifted["forecast_hour"].values, [0, 3])
        write_dataset(shifted, written_path)
        with File(written_path) as reopened:
            assert [reopened[time].forecast for time in reopened.times] == [0, 3]

    def test_write_dataset_rejects_forecast_hour_as_a_data_variable(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path).reset_coords("forecast_hour")
        assert "forecast_hour" in ds.data_vars

        with pytest.raises(ValueError, match="set_coords"):
            write_dataset(ds, written_path)
        assert not written_path.exists()

    def test_write_dataset_accepts_a_field_broadcast_over_time(self, tmp_path):
        source = tmp_path / "source.arl"
        dest = tmp_path / "written.arl"
        self.write_sample_file(source)
        with open_dataset(source) as ds:
            ds.load()
            ds["SHGT"] = ds["PRSS"].isel(time=0, drop=True).expand_dims(time=ds.time)
            write_dataset(ds, dest)

        with open_dataset(dest) as reopened:
            np.testing.assert_allclose(reopened["SHGT"].values, ds["SHGT"].values)

    def test_write_dataset_roundtrips_simple_dataset(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)

        write_dataset(ds, written_path)
        reopened = open_dataset(written_path)

        np.testing.assert_array_equal(
            reopened["forecast_hour"].values, ds["forecast_hour"].values
        )
        np.testing.assert_allclose(reopened["PRSS"].values, ds["PRSS"].values)
        np.testing.assert_allclose(reopened["TEMP"].values, ds["TEMP"].values)

    def test_the_index_record_size_is_known_before_writing(self, tmp_path):
        path = tmp_path / "source.arl"
        self.write_sample_file(path)
        with File(path) as arl:
            index = IndexRecord.from_position(arl.handle, 0)
        entries = [len(level.variables) for level in index.levels]

        assert _index_bytes(entries) == len(index.tobytes())

    def test_write_dataset_keeps_an_existing_file_unless_overwrite(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path)
        written_path.write_bytes(b"kept")

        assert write_dataset(ds, written_path) == written_path
        assert written_path.read_bytes() == b"kept"

        assert write_dataset(ds, written_path, overwrite=True) == written_path
        assert open_dataset(written_path).sizes == ds.sizes

    @pytest.mark.parametrize(
        ("fill", "warns"),
        [(0.005, True), (-0.005, True), (0.0123, False), (0.0, False)],
    )
    def test_write_dataset_warns_for_a_uniform_field_below_the_precision(
        self, tmp_path, fill, warns
    ):
        self.write_sample_file(tmp_path / "source.arl")
        ds = open_dataset(tmp_path / "source.arl")
        ds["TEMP"] = ds["TEMP"] * 0 + fill
        out = tmp_path / "written.arl"
        if warns:
            with pytest.warns(arlmet.ARLFormatWarning, match="TEMP at levels 1"):
                write_dataset(ds, out)
        else:
            write_dataset(ds, out)  # warnings are errors in this suite
        read = open_dataset(out)["TEMP"].values
        if warns:
            assert (read[..., 1:] == 0).all()
        else:
            np.testing.assert_allclose(read, fill, atol=0.01)

    def test_write_dataset_is_silent_for_a_nonuniform_field_below_the_precision(
        self, tmp_path
    ):
        self.write_sample_file(tmp_path / "source.arl")
        ds = open_dataset(tmp_path / "source.arl")
        ds["TEMP"] = ds["TEMP"] * 0 + 0.005
        ds["TEMP"][..., 3, 3] = 0.5
        write_dataset(ds, tmp_path / "written.arl")

    def test_write_dataset_converts_aware_times_to_utc_without_warning(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path).load()
        utc = pd.DatetimeIndex(ds.time.values)
        ds = ds.assign_coords(time=utc.tz_localize("UTC").tz_convert("America/Denver"))

        write_dataset(ds, written_path)  # warnings are errors in the tests

        assert list(File(written_path).times) == list(utc)

    def test_write_dataset_refuses_times_out_of_order(self, tmp_path):
        """HYSPLIT reads time steps in file order, so a later one must not come first."""
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        reversed_ds = open_dataset(source_path).isel(time=[1, 0])

        with pytest.raises(ValueError, match=r"is earlier than .*ds\.sortby\('time'\)"):
            write_dataset(reversed_ds, written_path)
        assert not written_path.exists()

        write_dataset(reversed_ds.sortby("time"), written_path)
        with File(written_path) as arl:
            assert arl.check() == []

    def test_write_dataset_refuses_uneven_time_steps(self, tmp_path):
        """HYSPLIT stops where the spacing changes (metset.f), so concat refuses it too (#441)."""
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path).load()
        later = ds.isel(time=[1]).assign_coords(time=[pd.Timestamp("2024-07-18 09:00")])

        with pytest.raises(
            ValueError, match=r"03:00 to 2024-07-18 09:00 is 6 h; the first two are 3 h"
        ):
            write_dataset(xr.concat([ds, later], "time"), written_path)
        assert not written_path.exists()

        even = later.assign_coords(time=[pd.Timestamp("2024-07-18 06:00")])
        write_dataset(xr.concat([ds, even], "time"), written_path)
        with File(written_path) as arl:
            assert arl.check() == []

    def test_write_dataset_refuses_levels_out_of_order(self, tmp_path):
        """Levels are written in Dataset order, so a reordered Dataset is refused."""
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        _write_column_file(source_path, axis=SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9]))
        ds = open_dataset(source_path)
        reordered = ds.isel(level=[1, 0, 2])

        with pytest.raises(ValueError, match=r"'level' coordinate must increase"):
            write_dataset(reordered, written_path)
        assert not written_path.exists()

        write_dataset(reordered.sortby("level"), written_path)
        np.testing.assert_allclose(
            open_dataset(written_path)["TEMP"].values, ds["TEMP"].values
        )

    @pytest.mark.parametrize("select", ["isel", "sel"])
    def test_a_scalar_level_says_to_keep_level_a_dimension(self, tmp_path, select):
        """`ds.isel(level=0)` leaves `level` a scalar: say so, with or without vertical_axis=."""
        source_path = tmp_path / "source.arl"
        _write_column_file(source_path, axis=SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9]))
        ds = open_dataset(source_path)
        one = getattr(ds, select)(level=0 if select == "isel" else 1)
        axis = SigmaAxis(levels=[1.0, 0.99])

        with pytest.raises(ValueError, match="keep 'level' a dimension"):
            write_dataset(one, tmp_path / "a.arl")
        with pytest.raises(ValueError, match="keep 'level' a dimension"):
            write_dataset(one, tmp_path / "b.arl", vertical_axis=axis)
        with pytest.raises(ValueError, match="keep 'level' a dimension"):
            one.arl.vertical_axis  # noqa: B018

    @pytest.mark.parametrize("dim", ["lat", "lon"])
    def test_write_dataset_rejects_a_descending_coordinate(self, tmp_path, dim):
        """Rows and columns are written in array order, so a flipped Dataset is refused."""
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        flipped = open_dataset(source_path).isel({dim: slice(None, None, -1)})

        with pytest.raises(ValueError, match=rf"coordinate '{dim}' must increase"):
            write_dataset(flipped, written_path)
        assert not written_path.exists()

        write_dataset(flipped.sortby(dim), written_path)
        np.testing.assert_allclose(
            open_dataset(written_path)["TEMP"].values,
            open_dataset(source_path)["TEMP"].values,
        )

    @pytest.mark.parametrize("dim", ["lat", "lon"])
    def test_write_dataset_rejects_an_edited_coordinate(self, tmp_path, dim):
        """The grid is written from arl_grid, so a lat or lon that disagrees is refused."""
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path).load()

        shifted = ds.assign_coords({dim: ds[dim] + 10})
        with pytest.raises(ValueError, match=rf"coordinate '{dim}' disagrees"):
            write_dataset(shifted, written_path)
        assert not written_path.exists()

        # Irregular spacing is refused too, not written back as regular.
        values = ds[dim].values.copy()
        values[3] += 0.5 * (values[1] - values[0])
        irregular = ds.assign_coords({dim: (dim, values)})
        with pytest.raises(ValueError, match=rf"coordinate '{dim}' disagrees"):
            write_dataset(irregular, written_path)

        # Unedited, and with the coordinate dropped, both write.
        write_dataset(ds, written_path)
        write_dataset(ds.drop_vars(dim), written_path)

    def test_write_dataset_accepts_longitudes_a_turn_apart(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path).load()

        write_dataset(ds.assign_coords(lon=ds.lon + 360), written_path)

        np.testing.assert_allclose(open_dataset(written_path).lon, ds.lon)

    def test_write_dataset_refuses_to_write_no_time_steps(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path).isel(time=slice(0, 0))

        with pytest.raises(ValueError, match="no time steps"):
            write_dataset(ds, written_path)
        assert not written_path.exists()

    @pytest.mark.parametrize(
        ("error", "message", "edit"),
        [
            (TypeError, "requires an xarray.Dataset", lambda ds: ds["TEMP"]),
            (ValueError, "'time' coordinate", lambda ds: ds.drop_vars("time")),
            (ValueError, "attrs\\['source'\\]", lambda ds: ds.assign_attrs(source="")),
            (ValueError, "'arl_grid' coordinate", lambda ds: ds.drop_vars("arl_grid")),
            (
                ValueError,
                "no data variables",
                lambda ds: ds.drop_vars(["PRSS", "TEMP"]),
            ),
            (
                ValueError,
                "non-empty string",
                lambda ds: ds.assign(TEMP=ds["TEMP"].assign_attrs(diff="")),
            ),
            (
                ValueError,
                "must start with 'DIF'",
                lambda ds: ds.assign(TEMP=ds["TEMP"].assign_attrs(diff="TEMP")),
            ),
            (ValueError, "parent-led", lambda ds: ds.assign(DIFT=ds["TEMP"])),
            (
                ValueError,
                "missing horizontal dimension 'lon'",
                lambda ds: ds.assign(TEMP=ds["TEMP"].isel(lon=0, drop=True)),
            ),
            (
                ValueError,
                "dimension 'lon' has size 3, expected 20",
                lambda ds: ds.isel(lon=slice(0, 3)),
            ),
            (
                ValueError,
                "must include the 'time' dimension",
                lambda ds: ds.assign(TEMP=ds["TEMP"].isel(time=0, drop=True)),
            ),
            (
                ValueError,
                "no shared level coordinate",
                lambda ds: ds.drop_vars("level"),
            ),
            (
                ValueError,
                "TEMP at level 1 has infinite values",
                lambda ds: ds.assign(TEMP=xr.full_like(ds["TEMP"], np.inf)),
            ),
        ],
    )
    def test_write_dataset_refuses_an_input_that_breaks_the_layout(
        self, tmp_path, error, message, edit
    ):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = edit(open_dataset(source_path))

        with pytest.raises(error, match=message):
            write_dataset(ds, written_path, vertical_axis=PressureAxis([0.0, 1000.0]))
        assert not written_path.exists()

    def test_write_dataset_defaults_missing_forecast_hours_to_zero(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path).drop_vars("forecast_hour")

        write_dataset(ds, written_path)

        with File(written_path) as reopened:
            assert [reopened[time].forecast for time in reopened.times] == [0, 0]

    def test_write_dataset_caps_forecast_hour_at_999(self, tmp_path):
        source_path = tmp_path / "source.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path).assign_coords(forecast_hour=("time", [1000, 5]))

        write_dataset(ds, tmp_path / "written.arl")

        with File(tmp_path / "written.arl") as reopened:
            assert [reopened[time].forecast for time in reopened.times] == [999, 5]

    def test_write_dataset_warns_once_for_uniform_fields(self, tmp_path):
        grid = make_test_grid()
        ds = arl_dataset(
            grid,
            PressureAxis(levels=[0.0, 1000.0, 850.0]),
            pd.date_range("2024-07-18", periods=2, freq="h"),
            source="TEST",
        )
        ds["TKEN"] = (("time", "level", "lat", "lon"), np.full((2, 2, 20, 20), 5e-5))

        with pytest.warns(ARLFormatWarning) as caught:
            write_dataset(ds, tmp_path / "uniform.arl")

        assert [str(w.message) for w in caught] == [
            "Uniform fields below ARL's packing precision read back as zero past the "
            "first column, in arl-met and in HYSPLIT: TKEN at levels 1, 2."
        ]
        assert caught[0].filename == __file__

    def test_write_dataset_warns_above_hysplits_level_limit_and_writes(self, tmp_path):
        grid = make_test_grid(nx=100)
        axis = PressureAxis(levels=[0.0, *np.linspace(1000.0, 100.0, 99)])
        ds = arl_dataset(
            grid, axis, pd.date_range("2024-07-18", periods=1), source="TEST"
        )
        ds["TEMP"] = (
            ("time", "level", "lat", "lon"),
            np.linspace(250.0, 300.0, 99 * 20 * 100).reshape(1, 99, 20, 100),
        )

        with pytest.warns(ARLFormatWarning, match="at most 98 levels"):
            write_dataset(ds, tmp_path / "tall.arl")

        with File(tmp_path / "tall.arl") as written:
            assert len(written.vertical_axis.levels) == 100

    @pytest.mark.parametrize("name", ["O3", "T", "TMPXX"])
    def test_variable_names_not_four_characters_are_refused(self, tmp_path, name):
        """A short name would be padded in the file and fail to match when read back."""
        grid = make_test_grid()
        axis = PressureAxis(levels=[0.0, 1000.0])
        field = np.ones((20, 20), "float32")

        with File(
            tmp_path / "a.arl", mode="w", source="TEST", grid=grid, vertical_axis=axis
        ) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=field)
            with pytest.raises(ValueError, match="exactly 4 characters"):
                rs.create_datarecord(name, level=1, forecast=0, data=field)
            assert len(rs) == 1  # the refused record was not added

        source = tmp_path / "source.arl"
        self.write_sample_file(source)
        ds = open_dataset(source).load().rename({"TEMP": name})
        out = tmp_path / "b.arl"
        with pytest.raises(ValueError, match="exactly 4 characters"):
            write_dataset(ds, out)
        assert not out.exists()

    def test_masked_cells_are_missing_not_their_fill_value(self, tmp_path):
        """A masked array's mask counts; the 1e20 fill under it must not be packed."""
        grid = make_test_grid()
        axis = PressureAxis(levels=[0.0, 1000.0])
        field = np.ma.masked_array(np.full((20, 20), 280.0), mask=False)
        field.data[2:4, 3:6] = 1e20
        field[2:4, 3:6] = np.ma.masked

        # Some cells masked: refused, naming the field, instead of 1e20 packed.
        with (
            pytest.raises(ValueError, match="TEMP at level 1 has 6 missing"),
            File(
                tmp_path / "a.arl",
                mode="w",
                source="TEST",
                grid=grid,
                vertical_axis=axis,
            ) as arl,
        ):
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=np.ones((20, 20)))
            rs.create_datarecord("TEMP", level=1, forecast=0, data=field)

        # Every cell masked: a missing field, as an all-NaN one is. Assigning
        # through record[:] reads the mask too.
        everything = np.ma.masked_all((20, 20))
        everything.data[:] = 1e20
        path = tmp_path / "b.arl"
        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=axis) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=np.ones((20, 20)))
            rs.create_datarecord("TEMP", level=1, forecast=0, data=everything)
            record = rs.create_datarecord("RELH", level=1, forecast=0)
            record[:] = everything
        ds = open_dataset(path)
        assert np.isnan(ds["TEMP"].values).all()
        assert np.isnan(ds["RELH"].values).all()

    def test_infinite_values_are_refused_naming_the_field(self, tmp_path):
        """An infinite cell is refused as such, not counted as a missing one."""
        grid = make_test_grid()
        axis = PressureAxis(levels=[0.0, 1000.0])
        field = np.full((20, 20), 280.0)
        field[5, 5] = np.inf
        with (
            pytest.raises(ValueError, match="TEMP at level 1 has infinite values"),
            File(
                tmp_path / "a.arl",
                mode="w",
                source="TEST",
                grid=grid,
                vertical_axis=axis,
            ) as arl,
        ):
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=np.ones((20, 20)))
            rs.create_datarecord("TEMP", level=1, forecast=0, data=field)

    def test_records_keep_their_values_when_the_input_is_reused(self, tmp_path):
        path = tmp_path / "reused.arl"
        axis = PressureAxis(levels=[0.0, 1000.0])
        field = np.full((20, 20), 1000.0, dtype=np.float32)
        with File(
            path, mode="w", source="TEST", grid=make_test_grid(), vertical_axis=axis
        ) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=field)
            field.fill(280.0)
            rs.create_datarecord("TEMP", level=1, forecast=0, data=field)

        with File(path) as arl:
            np.testing.assert_array_equal(arl[0][0, "PRSS"].read(), 1000.0)
            np.testing.assert_array_equal(arl[0][1, "TEMP"].read(), 280.0)

    def test_editing_a_record_preserves_fractions_and_leaves_the_input_alone(
        self, tmp_path
    ):
        path = tmp_path / "integer.arl"
        axis = PressureAxis(levels=[0.0])
        field = np.full((20, 20), 1000)
        with File(
            path, mode="w", source="TEST", grid=make_test_grid(), vertical_axis=axis
        ) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            record = rs.create_datarecord("PRSS", level=0, forecast=0)
            record[:] = field
            record[0, 0] = 1003.75

        assert field[0, 0] == 1000
        with File(path) as arl:
            assert arl[0][0, "PRSS"].read()[0, 0] == 1003.75

    def test_create_datarecord_rejects_data_of_the_wrong_shape(self, tmp_path):
        grid = make_test_grid()
        axis = PressureAxis(levels=[0.0, 1000.0])
        path = tmp_path / "short.arl"

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=axis) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18"), forecast=0)
            rs.create_datarecord(
                "PRSS", level=0, forecast=0, data=np.ones((20, 20), "float32")
            )
            with pytest.raises(ValueError, match=r"shape \(10, 20\).*\(20, 20\)"):
                rs.create_datarecord(
                    "TEMP", level=1, forecast=0, data=np.ones((10, 20), "float32")
                )
            assert len(rs) == 1  # the refused record was not added
            record = rs.create_datarecord("TEMP", level=1, forecast=0)
            with pytest.raises(ValueError, match="TEMP at level 1"):
                record[:] = np.ones((20, 10), "float32")
            record[:] = np.ones((20, 20), "float32")

    def test_write_dataset_surface_only_requires_vertical_axis(self, tmp_path):
        source_path = tmp_path / "surface.arl"
        written_path = tmp_path / "written.arl"

        self.write_surface_only_file(source_path)
        ds = open_dataset(source_path)

        with pytest.raises(
            ValueError, match="Surface-only datasets require an explicit vertical_axis"
        ):
            write_dataset(ds, written_path)

        write_dataset(ds, written_path, vertical_axis=PressureAxis(levels=[0.0]))
        reopened = open_dataset(written_path)
        np.testing.assert_allclose(reopened["PRSS"].values, ds["PRSS"].values)

    def test_write_dataset_rejects_missing_upper_level_slices(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)
        ds["TEMP"] = ds["TEMP"].where(ds["lat"] != ds["lat"][0])

        with pytest.raises(ValueError, match="contains missing values"):
            write_dataset(ds, written_path)

    def test_write_dataset_skips_all_nan_slices(self, tmp_path):
        """A variable stored on only some levels round-trips through a Dataset."""
        source_path = tmp_path / "partial.arl"
        written_path = tmp_path / "written.arl"
        grid = make_test_grid()
        vertical_axis = PressureAxis(levels=[0.0, 1000.0, 900.0])
        data = np.ones((grid.ny, grid.nx), dtype=np.float32)
        with File(
            source_path,
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=vertical_axis,
        ) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18 00:00"), forecast=0)
            rs.create_datarecord("TEMP", level=1, forecast=0, data=data)
            rs.create_datarecord("TEMP", level=2, forecast=0, data=2 * data)
            rs.create_datarecord("RELH", level=1, forecast=0, data=3 * data)

        ds = open_dataset(source_path)
        assert np.isnan(ds["RELH"].sel(level=2)).all()
        write_dataset(ds, written_path)

        with File(written_path) as reopened:
            records = reopened[reopened.times[0]].records
            assert [(r.level, r.variable) for r in records] == [
                (1, "RELH"),
                (1, "TEMP"),
                (2, "TEMP"),
            ]
        xr.testing.assert_identical(
            open_dataset(written_path).drop_encoding(), ds.drop_encoding()
        )

    @pytest.mark.parametrize("year", [1899, 1939, 2040, 2045])
    def test_times_outside_1940_to_2039_are_refused(self, tmp_path, year):
        grid = make_test_grid()
        axis = PressureAxis(levels=[0.0])
        time = pd.Timestamp(f"{year}-03-04 05:00")

        with File(
            tmp_path / "year.arl",
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=axis,
        ) as arl:
            with pytest.raises(ValueError, match=rf"1940 to 2039; got the year {year}"):
                arl.create_recordset(time)
            with pytest.raises(ValueError, match="1940 to 2039"):
                arl.add_record(
                    time, "PRSS", 0, forecast=0, data=np.ones((20, 20), "float32")
                )

        source_path = tmp_path / "source.arl"
        self.write_surface_only_file(source_path)
        ds = open_dataset(source_path)
        ds = ds.assign_coords(
            time=ds.time.values - ds.time.values[0] + np.datetime64(time)
        )
        with pytest.raises(ValueError, match="1940 to 2039"):
            write_dataset(ds, tmp_path / "written.arl", vertical_axis=axis)
        assert not (tmp_path / "written.arl").exists()

    @pytest.mark.parametrize("year", [1940, 2039])
    def test_the_first_and_last_year_round_trip(self, tmp_path, year):
        grid = make_test_grid()
        axis = PressureAxis(levels=[0.0])
        time = pd.Timestamp(f"{year}-12-31 23:00")
        path = tmp_path / "year.arl"

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=axis) as arl:
            arl.add_record(
                time, "PRSS", 0, forecast=0, data=np.ones((20, 20), "float32")
            )

        with File(path) as arl:
            assert arl.times == [time]

    def test_write_dataset_compacts_level_subset(self, tmp_path):
        source_path = tmp_path / "levels.arl"
        written_path = tmp_path / "written.arl"
        grid = make_test_grid()
        vertical_axis = PressureAxis(levels=[0.0, 1000.0, 900.0, 800.0])
        data = np.ones((grid.ny, grid.nx), dtype=np.float32)
        with File(
            source_path,
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=vertical_axis,
        ) as arl:
            rs = arl.create_recordset(pd.Timestamp("2024-07-18 00:00"), forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=data)
            for level in (1, 2, 3):
                rs.create_datarecord("TEMP", level=level, forecast=0, data=level * data)

        ds = open_dataset(source_path, levels=[0, 3])
        assert ds.arl.vertical_axis.levels.tolist() == [0.0, 800.0]
        write_dataset(ds, written_path)

        with File(written_path) as reopened:
            assert reopened.vertical_axis.levels.tolist() == [0.0, 800.0]
        reopened_ds = open_dataset(written_path)
        np.testing.assert_array_equal(reopened_ds["level"].values, [1])
        np.testing.assert_allclose(reopened_ds["TEMP"].values, ds["TEMP"].values)

        # ds.sel(level=...) on a full Dataset compacts the same way.
        full = open_dataset(source_path).sel(level=[2, 3])
        write_dataset(full, tmp_path / "sel.arl")
        with File(tmp_path / "sel.arl") as reopened:
            assert reopened.vertical_axis.levels.tolist() == [0.0, 900.0, 800.0]

    def test_write_dataset_rejects_overwriting_its_source(self, tmp_path):
        source_path = tmp_path / "source.arl"
        self.write_sample_file(source_path)
        size = source_path.stat().st_size
        ds = open_dataset(source_path)

        with pytest.raises(ValueError, match="same file as the input"):
            write_dataset(ds, source_path)
        assert source_path.stat().st_size == size

    def test_write_dataset_refuses_an_axis_that_relabels_the_levels(self, tmp_path):
        """The file's axis must be the one the Dataset's pressure coordinate describes."""
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path).load()  # one upper level, 1000 hPa

        with pytest.raises(ValueError, match=r"levels \[0.0, 925.0\].*'pressure'"):
            write_dataset(ds, written_path, vertical_axis=PressureAxis([0.0, 925.0]))
        with pytest.raises(ValueError, match="surface first"):
            write_dataset(ds, written_path, vertical_axis=PressureAxis([500.0, 1000.0]))
        flagged = ds.copy()
        flagged.attrs["vertical_flag"] = 1  # pressure values as a sigma axis
        with pytest.raises(ValueError, match="'pressure' does not match"):
            write_dataset(flagged, written_path)
        assert not written_path.exists()

        # The axis the coordinate describes, given explicitly, writes.
        write_dataset(ds, written_path, vertical_axis=PressureAxis([0.0, 1000.0]))
        assert File(written_path).vertical_axis.levels.tolist() == [0.0, 1000.0]

    def test_write_dataset_checks_explicit_vertical_axis_size(self, tmp_path):
        source_path = tmp_path / "source.arl"
        self.write_sample_file(source_path)
        ds = open_dataset(source_path)

        with pytest.raises(ValueError, match="vertical_axis has 3 levels"):
            write_dataset(
                ds,
                tmp_path / "written.arl",
                vertical_axis=PressureAxis(levels=[0.0, 1000.0, 900.0]),
            )

    def test_write_dataset_generates_diff_from_parent_attrs(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        # DIFT corrects the TKE, so write the upper-air field as TKEN.
        ds = open_dataset(source_path).rename({"TEMP": "TKEN"})
        ds["TKEN"].attrs["diff"] = "DIFT"

        write_dataset(ds, written_path)

        with File(written_path) as reopened:
            time0 = pd.Timestamp("2024-07-18 00:00")
            record = reopened[time0][(1, "TKEN")]
            assert record.diffs
            assert record.diffs[0].variable == "DIFT"

        reopened_ds = open_dataset(written_path)
        np.testing.assert_allclose(reopened_ds["TKEN"].values, ds["TKEN"].values)

    def test_write_dataset_rejects_invalid_diff_attr_name(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)
        ds["TEMP"].attrs["diff"] = "WDIFF"

        with pytest.raises(ValueError, match="must start with 'DIF'"):
            write_dataset(ds, written_path)

    def test_file_copy_is_byte_identical(self, tmp_path):
        """Read every record from a written file and rewrite it; the bytes must match."""
        source = tmp_path / "source.arl"
        copy = tmp_path / "copy.arl"

        self.write_sample_file(source)

        with (
            File(source) as src,
            File(
                copy,
                mode="w",
                source=src.source,
                grid=src.grid,
                vertical_axis=src.vertical_axis,
            ) as dst,
        ):
            for time in src.times:
                src_rs = src[time]
                dst_rs = dst.create_recordset(time, forecast=src_rs.forecast)
                for record in src_rs:
                    dst_rs.create_datarecord(
                        variable=record.variable,
                        level=record.level,
                        forecast=record.header.forecast,
                        data=np.asarray(record),
                    )

        assert source.read_bytes() == copy.read_bytes()

    def test_write_dataset_rejects_a_diff_the_name_table_does_not_pair(self, tmp_path):
        source_path = tmp_path / "source.arl"
        written_path = tmp_path / "written.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)
        ds["TEMP"].attrs["diff"] = "DIFT"

        with pytest.raises(ValueError, match="corrects TKEN or TKEU, not TEMP"):
            write_dataset(ds, written_path)
        assert not written_path.exists()

    def test_open_dataset_uses_lazy_variable_arrays(self, tmp_path):
        source_path = tmp_path / "source.arl"

        self.write_sample_file(source_path)
        ds = open_dataset(source_path)

        # TEMP is upper-air — LazilyIndexedArray directly wraps ArlVariableArray
        assert isinstance(ds["TEMP"].variable._data, indexing.LazilyIndexedArray)
        assert ds["TEMP"].variable._data.array.__class__.__name__ == "ArlVariableArray"

        # PRSS is surface — stripped via isel, so navigate through lazy wrappers
        backend = ds["PRSS"].variable._data
        while hasattr(backend, "array"):
            backend = backend.array
        assert backend.__class__.__name__ == "ArlVariableArray"

    def test_open_dataset_records_the_arlmet_version(self, tmp_path):
        path = tmp_path / "sample.arl"
        self.write_sample_file(path)
        assert open_dataset(path).attrs["arlmet_version"] == arlmet.__version__

    def test_open_dataset_sfc_vars_have_no_level_dim(self, tmp_path):
        path = tmp_path / "sample.arl"
        self.write_sample_file(path)
        ds = open_dataset(path)
        assert "level" not in ds["PRSS"].dims  # sfc var
        assert "level" in ds["TEMP"].dims  # upper var
        assert "PRSS" in ds.data_vars
        assert "TEMP" in ds.data_vars

    @staticmethod
    def _pack_args(
        data: np.ndarray,
    ) -> tuple[bytes, int, int, float, int, float]:
        packed, precision, exponent, initial_value = pack(data)
        return (
            packed.tobytes(),
            data.shape[1],
            data.shape[0],
            precision,
            exponent,
            initial_value,
        )


class TestForecastHourAbove99:
    """The label holds two digits of forecast hour, the index record three."""

    HOUR = pd.Timestamp("2025-09-01 00:00")

    @staticmethod
    def write_hour_100_file(path):
        """Write a file as ``pakrec`` does for hour 100: 99 in every label, 100 in the index."""
        grid = make_test_grid()
        data = np.arange(grid.nx * grid.ny, dtype=np.float32).reshape(grid.ny, grid.nx)
        with File(
            path,
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=PressureAxis(levels=[0.0, 1000.0]),
        ) as arl:
            rs = arl.create_recordset(TestForecastHourAbove99.HOUR, forecast=99)
            rs.create_datarecord("PRSS", level=0, forecast=99, data=data)
            rs.create_datarecord("TEMP", level=1, forecast=99, data=data + 200.0)
        raw = bytearray(path.read_bytes())
        assert raw[54:57] == b" 99"  # the index record's forecast field
        raw[54:57] = b"100"
        path.write_bytes(raw)

    @staticmethod
    def assert_hour_100(path):
        with File(path) as arl:
            assert arl[0].forecast == 100
            assert [record.forecast for record in arl[0].records] == [99, 99]
        with open(path, "rb") as handle:
            index = IndexRecord.from_position(handle, 0)
        assert index.forecast == 100
        assert index.header.forecast == 99

    def test_the_helper_file_reads_as_hysplit_writes_it(self, tmp_path):
        path = tmp_path / "h100.arl"
        self.write_hour_100_file(path)
        self.assert_hour_100(path)

    def test_file_writer_splits_the_hour_between_label_and_index_record(self, tmp_path):
        path = tmp_path / "written.arl"
        grid = make_test_grid()
        data = np.ones((grid.ny, grid.nx), dtype=np.float32)
        with File(
            path,
            mode="w",
            source="TEST",
            grid=grid,
            vertical_axis=PressureAxis(levels=[0.0, 1000.0]),
        ) as arl:
            rs = arl.create_recordset(self.HOUR, forecast=100)
            rs.create_datarecord("PRSS", level=0, forecast=100, data=data)
            rs.create_datarecord("TEMP", level=1, forecast=100, data=data)
        self.assert_hour_100(path)
        # the label bytes themselves: characters 8-9 of the first data record
        record_length = 50 + grid.nx * grid.ny
        raw = path.read_bytes()
        assert raw[8:10] == b"99"
        assert raw[record_length + 8 : record_length + 10] == b"99"

    def test_extract_subset_levels_keeps_the_hour(self, tmp_path):
        from arlmet import extract_subset

        path, out = tmp_path / "h100.arl", tmp_path / "levels.arl"
        self.write_hour_100_file(path)
        extract_subset(path, out, levels=[0, 1])
        self.assert_hour_100(out)

    def test_extract_subset_bbox_keeps_the_hour(self, tmp_path):
        from arlmet import extract_subset

        path, out = tmp_path / "h100.arl", tmp_path / "crop.arl"
        self.write_hour_100_file(path)
        extract_subset(path, out, bbox=(20.0, -10.0, 36.0, 6.0))
        self.assert_hour_100(out)

    def test_write_dataset_keeps_the_hour(self, tmp_path):
        path, out = tmp_path / "h100.arl", tmp_path / "rt.arl"
        self.write_hour_100_file(path)
        ds = open_dataset(path)
        np.testing.assert_array_equal(ds["forecast_hour"].values, [100])
        write_dataset(ds, out)
        self.assert_hour_100(out)

    def test_hour_above_999_raises(self, tmp_path):
        grid = make_test_grid()
        data = np.ones((grid.ny, grid.nx), dtype=np.float32)
        with (
            pytest.raises(ValueError, match="999"),
            File(
                tmp_path / "bad.arl",
                mode="w",
                source="TEST",
                grid=grid,
                vertical_axis=PressureAxis(levels=[0.0]),
            ) as arl,
        ):
            rs = arl.create_recordset(self.HOUR, forecast=1000)
            rs.create_datarecord("PRSS", level=0, forecast=99, data=data)


class TestLevelLimit:
    """A record's header numbers its level in two characters: 99 levels at most."""

    @staticmethod
    def axis(n_levels):
        return PressureAxis(levels=[0.0, *np.linspace(1000.0, 10.0, n_levels)])

    def test_header_refuses_level_100(self):
        from arlmet.record import Header

        header = Header(2024, 7, 18, 0, 0, 99, (0, 0), "TEMP", 0, 0.0, 0.0)
        assert len(header.tobytes()) == Header.N_BYTES
        with pytest.raises(ValueError, match="levels 0 to 99"):
            Header(2024, 7, 18, 0, 0, 100, (0, 0), "TEMP", 0, 0.0, 0.0).tobytes()

    def test_file_takes_99_levels(self, tmp_path):
        with File(
            tmp_path / "ok.arl",
            mode="w",
            source="TEST",
            grid=make_test_grid(),
            vertical_axis=self.axis(99),
        ) as arl:
            assert len(arl.vertical_axis.levels) == 100

    def test_file_refuses_100_levels(self, tmp_path):
        with pytest.raises(ValueError, match="at most 99 levels above the surface"):
            File(
                tmp_path / "too_many.arl",
                mode="w",
                source="TEST",
                grid=make_test_grid(),
                vertical_axis=self.axis(100),
            )
        with (
            File(
                tmp_path / "set.arl", mode="w", source="TEST", grid=make_test_grid()
            ) as arl,
            pytest.raises(ValueError, match="got 100"),
        ):
            arl.vertical_axis = self.axis(100)

    def test_write_dataset_refuses_100_levels_before_writing(self, tmp_path):
        from arlmet._xarray._coords import arl_dataset
        from arlmet.converters._common import latlon_grid

        lat, lon = np.arange(40.0, 45.0, 0.25), np.arange(-112.0, -107.0, 0.25)
        ds = arl_dataset(
            latlon_grid(lat, lon),
            self.axis(100),
            pd.date_range("2024-07-18", periods=1),
            source="TEST",
        )
        ds["TEMP"] = (
            ("time", "level", "lat", "lon"),
            np.full((1, 100, lat.size, lon.size), 250.0, dtype=np.float32),
        )
        dest = tmp_path / "too_many.arl"
        with pytest.raises(ValueError, match="at most 99 levels above the surface"):
            write_dataset(ds, dest)
        assert list(tmp_path.iterdir()) == []
