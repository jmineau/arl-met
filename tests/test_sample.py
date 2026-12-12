"""Tests for point-sampling helpers."""

import numpy as np
import pandas as pd
import pyproj
import pytest

import arlmet
from arlmet import File, sample_points
from arlmet._grid import Grid, Projection
from arlmet.vertical import (
    HybridAxis,
    PressureAxis,
    SigmaAxis,
    TerrainAxis,
    WrfAxis,
)

from ._helpers import make_test_grid, writes_small_uniform_fields

_DZ = 9.88  # m/hPa used to build synthetic HGTS for pressure-level test fixtures
# TEMP at 950 hPa at (20.5, -9.5) in write_sampling_file: level 0 is the ground,
# at PRSS (1001.5 hPa there) with TEMP 285.5 K, and 950 hPa is read in ln p up to
# 900 hPa (295.5 K), as heights are (#214).
_T950 = 285.5 + 10.0 * np.log(1001.5 / 950.0) / np.log(1001.5 / 900.0)


def write_sampling_file(path, *, time: pd.Timestamp, temp_offset: float = 0.0):
    grid = make_test_grid()
    vertical_axis = PressureAxis(levels=[0.0, 900.0, 800.0])
    yy, xx = np.meshgrid(np.arange(grid.ny), np.arange(grid.nx), indexing="ij")
    base = 10.0 * yy + xx

    terrain = 100.0 + base
    surface_pressure = 1000.0 + 2.0 * yy + xx
    temp0 = 280.0 + temp_offset + base
    temp1 = 290.0 + temp_offset + base
    temp2 = 300.0 + temp_offset + base
    hgts0 = terrain + np.maximum((surface_pressure - 1000.0) * _DZ, 0.0)
    hgts1 = terrain + (surface_pressure - 900.0) * _DZ
    hgts2 = terrain + (surface_pressure - 800.0) * _DZ

    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        rs.create_datarecord(
            "SHGT", level=0, forecast=0, data=terrain.astype(np.float32)
        )
        rs.create_datarecord(
            "PRSS", level=0, forecast=0, data=surface_pressure.astype(np.float32)
        )
        for level_index, (temp, hgts) in enumerate(
            zip([temp0, temp1, temp2], [hgts0, hgts1, hgts2], strict=True)
        ):
            rs.create_datarecord(
                "TEMP", level=level_index, forecast=0, data=temp.astype(np.float32)
            )
            rs.create_datarecord(
                "HGTS", level=level_index, forecast=0, data=hgts.astype(np.float32)
            )

    return {
        "grid": grid,
        "vertical_axis": vertical_axis,
        "terrain": terrain.astype(np.float32),
        "surface_pressure": surface_pressure.astype(np.float32),
        "temp0": temp0.astype(np.float32),
        "temp1": temp1.astype(np.float32),
        "temp2": temp2.astype(np.float32),
    }


_Z_PHI1 = [17.98, 14.73, 13.09, 11.98, 11.15, 10.52, 10.04, 9.75, 8.88]
_Z_PHI2 = [31.37, 27.02, 24.59, 22.92, 21.65, 20.66, 19.83, 19.13, 18.51]


def _level_dz(pressure_level: float) -> float:
    """Scale height (m/hPa) for a given pressure level, used to build test HGTS."""
    if pressure_level >= 100.0:
        return _Z_PHI1[min(int(pressure_level // 100), len(_Z_PHI1) - 1)]
    return _Z_PHI2[min(int(pressure_level // 10), len(_Z_PHI2) - 1)]


def write_deep_sampling_file(path, *, time: pd.Timestamp, temp_offset: float = 0.0):
    grid = make_test_grid(nx=30, ny=30)
    levels = [
        0.0,
        900.0,
        800.0,
        700.0,
        600.0,
        500.0,
        400.0,
        300.0,
        200.0,
        100.0,
        50.0,
        10.0,
        1.0,
    ]
    vertical_axis = PressureAxis(levels=levels)
    yy, xx = np.meshgrid(np.arange(grid.ny), np.arange(grid.nx), indexing="ij")
    base = 0.1 * yy + 0.1 * xx

    terrain = 100.0 + base
    surface_pressure = 1000.0 + yy + xx

    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        rs.create_datarecord(
            "SHGT", level=0, forecast=0, data=terrain.astype(np.float32)
        )
        rs.create_datarecord(
            "PRSS", level=0, forecast=0, data=surface_pressure.astype(np.float32)
        )
        for level_index, pressure_level in enumerate(levels):
            temp = 280.0 + temp_offset + 5.0 * level_index + base
            rs.create_datarecord(
                "TEMP", level=level_index, forecast=0, data=temp.astype(np.float32)
            )
            agl = np.maximum(
                (surface_pressure - pressure_level) * _level_dz(pressure_level), 0.0
            )
            hgts = (terrain + agl).astype(np.float32)
            rs.create_datarecord("HGTS", level=level_index, forecast=0, data=hgts)

    return {
        "grid": grid,
        "vertical_axis": vertical_axis,
        "terrain": terrain.astype(np.float32),
        "surface_pressure": surface_pressure.astype(np.float32),
    }


class TestPointSampling:
    def test_sample_points_interpolates_native_and_pressure_queries(self, tmp_path):
        path = tmp_path / "points.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file(path, time=time)

        points = pd.DataFrame(
            {
                "lon": [20.5, 20.5],
                "lat": [-9.5, -9.5],
                "z": [0.5, 950.0],
            }
        )

        with File(path) as arl:
            native = sample_points(
                arl, points.iloc[[0]], ["TEMP", "PRSS"], time=time, z_kind="native"
            )
            pressure_points = sample_points(
                arl,
                points.iloc[[1]],
                ["TEMP", "pressure"],
                time=time,
                z_kind="pressure",
            )

        np.testing.assert_allclose(native["TEMP"].iloc[0], 290.5)
        np.testing.assert_allclose(native["PRSS"].iloc[0], 1001.5)
        np.testing.assert_allclose(pressure_points["TEMP"].iloc[0], _T950, rtol=1e-6)
        np.testing.assert_allclose(pressure_points["pressure"].iloc[0], 950.0)

    def test_sample_points_supports_agl_and_msl_queries(self, tmp_path):
        path = tmp_path / "points.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file(path, time=time)

        surface_pressure = 1001.5
        terrain = 105.5
        # Level 0 is the ground (0 m AGL, PRSS), as in HYSPLIT's prfprs, whatever
        # its HGTS record says; level 1 is (PRSS - 900) * _DZ above it.
        z1 = (surface_pressure - 900.0) * _DZ
        z_agl_mid = 0.5 * z1
        z_msl_mid = z_agl_mid + terrain
        # Pressure is linear in ln p, as in prfprs: the geometric mean halfway.
        p_mid = np.sqrt(surface_pressure * 900.0)  # 949.39 hPa, not 950.75

        points = pd.DataFrame(
            {
                "lon": [20.5, 20.5],
                "lat": [-9.5, -9.5],
                "z": [z_agl_mid, z_msl_mid],
            }
        )

        with File(path) as arl:
            agl = sample_points(
                arl,
                points.iloc[[0]],
                ["TEMP", "pressure"],
                time=time,
                z_kind="agl",
                file_levels=True,
            )
            msl = sample_points(
                arl,
                points.iloc[[1]],
                ["TEMP", "pressure"],
                time=time,
                z_kind="msl",
                file_levels=True,
            )

        np.testing.assert_allclose(agl["TEMP"].iloc[0], 290.5, atol=0.01)
        np.testing.assert_allclose(agl["pressure"].iloc[0], p_mid, atol=0.01)
        np.testing.assert_allclose(msl["TEMP"].iloc[0], 290.5, atol=0.01)
        np.testing.assert_allclose(msl["pressure"].iloc[0], p_mid, atol=0.01)

    def test_module_sample_points_dispatches_across_multiple_sources_by_time(
        self, tmp_path
    ):
        path0 = tmp_path / "points0.arl"
        path1 = tmp_path / "points1.arl"
        time0 = pd.Timestamp("2024-07-18 00:00")
        time1 = pd.Timestamp("2024-07-18 03:00")
        write_sampling_file(path0, time=time0, temp_offset=0.0)
        write_sampling_file(path1, time=time1, temp_offset=20.0)

        points = pd.DataFrame(
            {
                "time": [time0, time1],
                "lon": [20.5, 20.5],
                "lat": [-9.5, -9.5],
                "z": [950.0, 950.0],
            }
        )

        with File(path0) as f0, File(path1) as f1:
            result = sample_points([f0, f1], points, ["TEMP"], z_kind="pressure")

        np.testing.assert_allclose(
            result["TEMP"].to_numpy(), [_T950, _T950 + 20.0], rtol=1e-6
        )

    @pytest.mark.parametrize(
        "zoned", [pd.Timestamp("2024-07-18 00:00", tz="UTC"), "2024-07-17 18:00-06:00"]
    )
    def test_time_with_a_time_zone_is_converted_to_utc(self, tmp_path, zoned):
        path = tmp_path / "zone.arl"
        write_sampling_file(path, time=pd.Timestamp("2024-07-18 00:00"))
        points = {"lon": [20.5], "lat": [-9.5], "z": [950.0]}

        by_column = sample_points(
            path, {**points, "time": [pd.Timestamp(zoned)]}, ["TEMP"], z_kind="pressure"
        )
        by_argument = sample_points(
            path, points, ["TEMP"], time=zoned, z_kind="pressure"
        )

        np.testing.assert_allclose(by_column["TEMP"].to_numpy(), [_T950], rtol=1e-6)
        np.testing.assert_allclose(by_argument["TEMP"].to_numpy(), [_T950], rtol=1e-6)

    def test_time_column_with_mixed_utc_offsets_is_converted_to_utc(self, tmp_path):
        path = tmp_path / "mixed.arl"
        write_sampling_file(path, time=pd.Timestamp("2024-07-18 00:00"))
        # One instant, written with two offsets, as local times across a DST switch are
        zoned = ["2024-07-17 18:00-06:00", "2024-07-17 19:00-05:00"]
        points = {"lon": [20.5, 20.5], "lat": [-9.5, -9.5], "z": [950.0, 950.0]}

        result = sample_points(
            path, {**points, "time": zoned}, ["TEMP"], z_kind="pressure"
        )

        np.testing.assert_allclose(result["TEMP"].to_numpy(), [_T950, _T950], rtol=1e-6)

    def test_time_column_with_strings_in_different_formats(self, tmp_path):
        time0 = pd.Timestamp("2024-07-18 00:00")
        time1 = pd.Timestamp("2024-07-18 01:00")
        paths = [tmp_path / "a.arl", tmp_path / "b.arl"]
        write_sampling_file(paths[0], time=time0)
        write_sampling_file(paths[1], time=time1, temp_offset=20.0)
        points = {
            "lon": [20.5, 20.5],
            "lat": [-9.5, -9.5],
            "z": [950.0, 950.0],
            "time": ["2024-07-18", "2024-07-18 01:00"],
        }

        result = sample_points(paths, points, ["TEMP"], z_kind="pressure")

        np.testing.assert_allclose(
            result["TEMP"].to_numpy(), [_T950, _T950 + 20.0], rtol=1e-6
        )

    @pytest.mark.parametrize("as_row", [False, True])
    def test_one_point_as_scalars_or_a_row(self, tmp_path, as_row):
        path = tmp_path / "one.arl"
        write_sampling_file(path, time=pd.Timestamp("2024-07-18 00:00"))
        point = {"lon": 20.5, "lat": -9.5, "z": 950.0, "id": "a"}
        if as_row:
            point = pd.DataFrame([point]).iloc[0]

        result = sample_points(path, point, ["TEMP"], z_kind="pressure")

        assert len(result) == 1
        assert result["id"].iloc[0] == "a"
        np.testing.assert_allclose(result["TEMP"].to_numpy(), [_T950], rtol=1e-6)

    def test_module_sample_points_accepts_single_path(self, tmp_path):
        path = tmp_path / "single.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file(path, time=time, temp_offset=0.0)

        points = pd.DataFrame(
            {"lon": [20.5], "lat": [-9.5], "z": [950.0], "time": [time]}
        )

        # Path is opened and closed internally; no `with` needed.
        result = sample_points(path, points, ["TEMP"], z_kind="pressure")
        np.testing.assert_allclose(result["TEMP"].to_numpy(), [_T950], rtol=1e-6)

    def test_result_records_the_arlmet_version(self, tmp_path):
        path = tmp_path / "version.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file(path, time=time)
        points = pd.DataFrame(
            {"lon": [20.5], "lat": [-9.5], "z": [950.0], "time": [time]}
        )
        result = sample_points(path, points, ["TEMP"], z_kind="pressure")
        assert result.attrs["arlmet_version"] == arlmet.__version__

    def test_result_records_model_top_only_at_heights_with_one(self, tmp_path):
        path = tmp_path / "top.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_deep_sampling_file(path, time=time)
        points = pd.DataFrame(
            {"lon": [20.5], "lat": [-9.5], "z": [500.0], "time": [time]}
        )

        default = sample_points(path, points, ["TEMP"], z_kind="agl")
        assert default.attrs["model_top"] == 10000.0
        explicit = sample_points(path, points, ["TEMP"], z_kind="msl", model_top=18000)
        assert explicit.attrs["model_top"] == 18000.0
        assert (
            "model_top"
            not in sample_points(
                path, points, ["TEMP"], z_kind="agl", file_levels=True
            ).attrs
        )
        assert (
            "model_top"
            not in sample_points(path, points, ["TEMP"], z_kind="pressure").attrs
        )

    def test_module_sample_points_accepts_sequence_of_paths(self, tmp_path):
        path0 = tmp_path / "p0.arl"
        path1 = tmp_path / "p1.arl"
        time0 = pd.Timestamp("2024-07-18 00:00")
        time1 = pd.Timestamp("2024-07-18 03:00")
        write_sampling_file(path0, time=time0, temp_offset=0.0)
        write_sampling_file(path1, time=time1, temp_offset=20.0)

        points = pd.DataFrame(
            {
                "time": [time0, time1],
                "lon": [20.5, 20.5],
                "lat": [-9.5, -9.5],
                "z": [950.0, 950.0],
            }
        )

        result = sample_points([path0, path1], points, ["TEMP"], z_kind="pressure")
        np.testing.assert_allclose(
            result["TEMP"].to_numpy(), [_T950, _T950 + 20.0], rtol=1e-6
        )

    def test_module_sample_points_leaves_caller_opened_file_open(self, tmp_path):
        path = tmp_path / "caller.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file(path, time=time, temp_offset=0.0)

        points = pd.DataFrame(
            {"lon": [20.5], "lat": [-9.5], "z": [950.0], "time": [time]}
        )

        with File(path) as f:
            sample_points(f, points, ["TEMP"], z_kind="pressure")
            # The caller still owns f and it remains usable afterward.
            again = sample_points(f, points, ["TEMP"], z_kind="pressure")
        np.testing.assert_allclose(again["TEMP"].to_numpy(), [_T950], rtol=1e-6)

    def test_sample_points_supports_simple_slant_path(self, tmp_path):
        path = tmp_path / "slant.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_deep_sampling_file(path, time=time)

        points = pd.DataFrame(
            {
                "lon": np.linspace(20.0, 20.1, 1000, dtype=float),
                "lat": np.linspace(-10.0, -9.9, 1000, dtype=float),
                "z": np.linspace(0.0, 20000.0, 1000, dtype=float),
            }
        )

        with File(path) as arl:
            sampled = sample_points(
                arl,
                points,
                ["TEMP", "pressure"],
                time=time,
                z_kind="agl",
                file_levels=True,
            )

        assert len(sampled) == 1000
        # ln p in float32 is within a few units in the last place of 1000 hPa.
        np.testing.assert_allclose(sampled["pressure"].iloc[0], 1000.0, rtol=1e-6)
        np.testing.assert_allclose(sampled["TEMP"].iloc[0], 280.0, atol=1e-5)

        finite_pressure = sampled["pressure"].dropna().to_numpy()
        finite_temp = sampled["TEMP"].dropna().to_numpy()
        assert finite_pressure.size > 100
        assert finite_temp.size == finite_pressure.size
        assert np.all(np.diff(finite_pressure) <= 1e-5)
        assert finite_temp[-1] > finite_temp[0]


# --- sigma (flag=1), hybrid (flag=4), and terrain (flag=3) fixtures ---


_SIGMA_HYBRID_AXES = {
    "sigma": SigmaAxis(levels=[1.0, 0.9, 0.8], offset=0.0),
    "hybrid": HybridAxis(levels=[0.995, 0.9, 0.8]),  # floor_p 0: pure sigma
}


def write_sigma_hybrid_sampling_file(path, *, time: pd.Timestamp, kind: str):
    """
    Sigma (flag=1, p_top 0) or hybrid (flag=4) file, by *kind*.

    Both give the levels 1000, 900, 800 hPa with PRSS=1000 hPa (the hybrid's
    level 0 is the surface). No HGTS and no PRES, as in real files: heights
    are derived via hypsometric. T02M = 280 K at the ground; TEMP at levels 1
    and 2: 290, 300 K (uniform grid). terrain (SHGT) = 100 m.
    """
    grid = make_test_grid()
    vertical_axis = _SIGMA_HYBRID_AXES[kind]
    terrain_data = np.full((grid.ny, grid.nx), 100.0, dtype=np.float32)
    surface_pressure = np.full((grid.ny, grid.nx), 1000.0, dtype=np.float32)

    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=terrain_data)
        rs.create_datarecord("PRSS", level=0, forecast=0, data=surface_pressure)
        t02m = np.full((grid.ny, grid.nx), 280.0, dtype=np.float32)
        rs.create_datarecord("T02M", level=0, forecast=0, data=t02m)
        for level_index, temp_val in [(1, 290.0), (2, 300.0)]:
            temp = np.full((grid.ny, grid.nx), temp_val, dtype=np.float32)
            rs.create_datarecord("TEMP", level=level_index, forecast=0, data=temp)

    return {
        "grid": grid,
        "vertical_axis": vertical_axis,
        "terrain": terrain_data,
        "surface_pressure": surface_pressure,
    }


def write_terrain_sampling_file(path, *, time: pd.Timestamp):
    """
    Terrain-following (flag=3) file.

    Level heights (AGL): [0, 100, 500] m.
    TEMP: 280, 290, 300 K at each level (uniform grid).
    terrain (SHGT) = 200 m.
    No PRSS — not needed for flag=3 AGL queries.
    """
    grid = make_test_grid()
    vertical_axis = TerrainAxis(levels=[0.0, 100.0, 500.0])
    terrain_data = np.full((grid.ny, grid.nx), 200.0, dtype=np.float32)

    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=terrain_data)
        for level_index, temp_val in enumerate([280.0, 290.0, 300.0]):
            temp = np.full((grid.ny, grid.nx), temp_val, dtype=np.float32)
            rs.create_datarecord("TEMP", level=level_index, forecast=0, data=temp)

    return {
        "grid": grid,
        "vertical_axis": vertical_axis,
        "terrain": terrain_data,
    }


# arl-met's R_d / g (HYSPLIT's prfmod constants, #150), m/K
_RD_OVER_G = 287.04 / 9.80616


def _ground_up_agl(pressures, temps):
    """
    Heights AGL by hand, from the ground up: each layer is (R_d/g) * mean T * ln(p_below/p_above).

    *pressures* and *temps* start at the ground (PRSS and T02M) and are dry, so T is
    the virtual temperature.
    """
    z = [0.0]
    for k in range(1, len(pressures)):
        t_mean = 0.5 * (temps[k - 1] + temps[k])
        z.append(z[-1] + _RD_OVER_G * t_mean * np.log(pressures[k - 1] / pressures[k]))
    return np.array(z)


# The sigma and hybrid fixtures: ground 1000 hPa and 280 K, then 900 hPa 290 K, 800 hPa 300 K.
_FIXTURE_AGL = _ground_up_agl([1000.0, 900.0, 800.0], [280.0, 290.0, 300.0])


@pytest.mark.parametrize("kind", ["sigma", "hybrid"])
class TestSigmaHybridSampling:
    """
    Sigma (flag=1) and hybrid (flag=4) files: levels 1000, 900, 800 hPa.

    Heights derived via hypsometric integration from PRSS + TEMP.
    TEMP: [280, 290, 300] K.
    """

    def test_native_z_kind(self, tmp_path, kind):
        path = tmp_path / f"{kind}.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sigma_hybrid_sampling_file(path, time=time, kind=kind)

        # midpoint between levels 0 and 1 (z_kind="native" uses integer level indices)
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [0.5]})
        with File(path) as arl:
            result = sample_points(arl, points, ["TEMP"], time=time, z_kind="native")

        np.testing.assert_allclose(result["TEMP"].iloc[0], 285.0, atol=1e-4)

    def test_pressure_z_kind(self, tmp_path, kind):
        path = tmp_path / f"{kind}.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sigma_hybrid_sampling_file(path, time=time, kind=kind)

        # 950 hPa between 1000 and 900 hPa, read in ln p (#214): 284.87 K, not 285
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [950.0]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP", "pressure"], time=time, z_kind="pressure"
            )

        frac = np.log(1000.0 / 950.0) / np.log(1000.0 / 900.0)
        np.testing.assert_allclose(
            result["TEMP"].iloc[0], 280.0 + 10.0 * frac, atol=1e-4
        )
        np.testing.assert_allclose(result["pressure"].iloc[0], 950.0, atol=1e-4)

    def test_agl_z_kind(self, tmp_path, kind):
        path = tmp_path / f"{kind}.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sigma_hybrid_sampling_file(path, time=time, kind=kind)

        # Halfway between the ground (T02M 280 K) and level 1 (290 K)
        agl = _FIXTURE_AGL
        z_mid = 0.5 * (agl[0] + agl[1])

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [float(z_mid)]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="agl", file_levels=True
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], 285.0, atol=1e-3)

    def test_msl_z_kind(self, tmp_path, kind):
        path = tmp_path / f"{kind}.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sigma_hybrid_sampling_file(path, time=time, kind=kind)

        # terrain=100m; MSL = AGL + terrain
        agl = _FIXTURE_AGL
        z_mid_msl = 0.5 * (agl[0] + agl[1]) + 100.0

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [float(z_mid_msl)]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="msl", file_levels=True
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], 285.0, atol=1e-3)


def test_hybrid_native_levels_above_level_one_need_no_prss(tmp_path):
    # #308: the ground row, which needs PRSS, matters only below level 1.
    path = tmp_path / "hybrid.arl"
    grid = make_test_grid()
    with File(
        path,
        mode="w",
        source="TEST",
        grid=grid,
        vertical_axis=HybridAxis(levels=[1.0, 0.99, 0.95, 0.9]),
    ) as arl:
        rs = arl.create_recordset("2024-07-18")
        for level, temp in [(1, 290.0), (2, 285.0), (3, 280.0)]:
            data = np.full((grid.ny, grid.nx), temp, dtype=np.float32)
            rs.create_datarecord("TEMP", level=level, forecast=0, data=data)
    above = pd.DataFrame({"lon": [25.0], "lat": [-5.0], "z": [1.5]})
    result = sample_points(path, above, ["TEMP"], z_kind="native")
    np.testing.assert_allclose(result["TEMP"], [287.5])
    below = above.assign(z=0.5)
    with pytest.raises(ValueError, match="PRSS"):
        sample_points(path, below, ["TEMP"], z_kind="native")


def test_a_native_point_does_not_depend_on_the_others_in_the_call(tmp_path):
    # The ground row serves a target below level 1 only: with level 1 missing,
    # a target at 1.5 is NaN whether or not another target is below level 1.
    path = tmp_path / "sigma.arl"
    grid = make_test_grid()

    def full(value):
        return np.full((grid.ny, grid.nx), value, dtype=np.float32)

    with File(
        path,
        mode="w",
        source="TEST",
        grid=grid,
        vertical_axis=SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9]),
    ) as arl:
        rs = arl.create_recordset("2024-07-18")
        rs.create_datarecord("PRSS", level=0, forecast=0, data=full(850.0))
        rs.create_datarecord("T02M", level=0, forecast=0, data=full(290.0))
        rs.create_datarecord("TEMP", level=1, forecast=0, data=full(np.nan))
        rs.create_datarecord("TEMP", level=2, forecast=0, data=full(280.0))
    one = pd.DataFrame({"lon": [25.0], "lat": [-5.0], "z": [1.5]})
    both = pd.DataFrame({"lon": [25.0, 25.0], "lat": [-5.0, -5.0], "z": [1.5, 0.5]})
    alone = sample_points(path, one, ["TEMP"], z_kind="native")["TEMP"]
    together = sample_points(path, both, ["TEMP"], z_kind="native")["TEMP"]
    assert np.isnan(alone.iloc[0])
    assert np.isnan(together.iloc[0])
    assert np.isfinite(together.iloc[1])


def write_sampling_file_with_hgts(path, *, time: pd.Timestamp):
    """
    Pressure-level (flag=2) file with HGTS records.

    levels=[1000, 900, 800] hPa, terrain=200m, PRSS=1000 hPa.
    HGTS=[200, 1200, 2200]m → AGL=[0, 1000, 2000]m.
    TEMP: 280, 290, 300 K at each level.
    """
    grid = make_test_grid()
    vertical_axis = PressureAxis(levels=[0.0, 900.0, 800.0])
    terrain_data = np.full((grid.ny, grid.nx), 200.0, dtype=np.float32)
    surface_pressure = np.full((grid.ny, grid.nx), 1000.0, dtype=np.float32)
    hgts_values = [200.0, 1200.0, 2200.0]

    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=terrain_data)
        rs.create_datarecord("PRSS", level=0, forecast=0, data=surface_pressure)
        for level_index, (temp_val, hgts_val) in enumerate(
            zip([280.0, 290.0, 300.0], hgts_values, strict=True)
        ):
            temp = np.full((grid.ny, grid.nx), temp_val, dtype=np.float32)
            hgts = np.full((grid.ny, grid.nx), hgts_val, dtype=np.float32)
            rs.create_datarecord("TEMP", level=level_index, forecast=0, data=temp)
            rs.create_datarecord("HGTS", level=level_index, forecast=0, data=hgts)

    return {
        "grid": grid,
        "vertical_axis": vertical_axis,
        "terrain": terrain_data,
        "hgts": np.array(hgts_values, dtype=np.float32),
        "agl": np.array(hgts_values, dtype=np.float32) - 200.0,
    }


class TestHgtsBasedSampling:
    """
    Pressure-level (flag=2) file with distinct HGTS values.

    HGTS=[200,1200,2200]m, terrain=200m → AGL=[0,1000,2000]m.
    TEMP=[280,290,300]K. Pressure=[1000,900,800]hPa.
    """

    def test_flag2_agl(self, tmp_path):
        path = tmp_path / "hgts.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file_with_hgts(path, time=time)

        # 500m AGL = midpoint of [0, 1000] → TEMP=285; pressure is linear in
        # ln p, as in HYSPLIT's prfprs: sqrt(1000 * 900) = 948.68, not 950.
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [500.0]})
        with File(path) as arl:
            result = sample_points(
                arl,
                points,
                ["TEMP", "pressure"],
                time=time,
                z_kind="agl",
                file_levels=True,
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], 285.0, atol=1e-4)
        np.testing.assert_allclose(
            result["pressure"].iloc[0], np.sqrt(1000.0 * 900.0), rtol=1e-6
        )

    def test_flag2_msl_uses_hgts_directly(self, tmp_path):
        path = tmp_path / "hgts.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file_with_hgts(path, time=time)

        # 700m MSL = midpoint of HGTS [200, 1200] → TEMP=285, pressure (ln p)
        # the geometric mean of 1000 and 900 hPa
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [700.0]})
        with File(path) as arl:
            result = sample_points(
                arl,
                points,
                ["TEMP", "pressure"],
                time=time,
                z_kind="msl",
                file_levels=True,
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], 285.0, atol=1e-4)
        np.testing.assert_allclose(
            result["pressure"].iloc[0], np.sqrt(1000.0 * 900.0), rtol=1e-6
        )

    def test_flag2_pressure_virtual_variable_agl(self, tmp_path):
        path = tmp_path / "hgts.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sampling_file_with_hgts(path, time=time)

        # 1000m AGL = exact level 1 in HGTS space → pressure = 900 hPa
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [1000.0]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["pressure"], time=time, z_kind="agl", file_levels=True
            )

        np.testing.assert_allclose(result["pressure"].iloc[0], 900.0, atol=1e-4)


class TestTerrainFollowingSampling:
    """
    Terrain-following (flag=3) file.

    Level AGL heights: [0, 100, 500] m.
    TEMP: [280, 290, 300] K. Terrain: 200 m.
    """

    def test_native_z_kind(self, tmp_path):
        path = tmp_path / "terrain.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_terrain_sampling_file(path, time=time)

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [0.5]})
        with File(path) as arl:
            result = sample_points(arl, points, ["TEMP"], time=time, z_kind="native")

        np.testing.assert_allclose(result["TEMP"].iloc[0], 285.0, atol=1e-4)

    def test_agl_z_kind_no_prss_needed(self, tmp_path):
        path = tmp_path / "terrain.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_terrain_sampling_file(path, time=time)

        # level 1 is at 100 (1 - 200 / 20000) = 99 m (prfter), so 50 m is 50/99 of the way up
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [50.0]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="agl", file_levels=True
            )

        np.testing.assert_allclose(
            result["TEMP"].iloc[0], 280.0 + 10.0 * 50 / 99, atol=1e-4
        )

    def test_msl_z_kind(self, tmp_path):
        path = tmp_path / "terrain.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_terrain_sampling_file(path, time=time)

        # terrain = 200m; 250m MSL = 50m AGL ; level 1 is at 99 m
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [250.0]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="msl", file_levels=True
            )

        np.testing.assert_allclose(
            result["TEMP"].iloc[0], 280.0 + 10.0 * 50 / 99, atol=1e-4
        )

    @pytest.mark.parametrize("variable", ["TEMP", "pressure"])
    def test_pressure_z_kind_without_pres_raises(self, tmp_path, variable):
        # Both variables are refused alike; "pressure" used to echo z (#307).
        path = tmp_path / "terrain.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_terrain_sampling_file(path, time=time)

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [500.0]})
        with File(path) as arl, pytest.raises(ValueError, match="needs PRES"):
            sample_points(arl, points, [variable], time=time, z_kind="pressure")

    def test_pressure_z_kind_reads_pres(self, tmp_path):
        # The issue's file: ground at 800 hPa (PRSS), PRES and TEMP at three levels.
        path = tmp_path / "terrain_pres.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        grid = make_test_grid()
        full = np.ones((grid.ny, grid.nx), dtype=np.float32)
        axis = TerrainAxis(levels=[0.0, 500.0, 1000.0, 2000.0])
        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=axis) as arl:
            rs = arl.create_recordset(time)
            rs.create_datarecord("SHGT", level=0, forecast=0, data=full * 2000.0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=full * 800.0)
            for level, z in enumerate(axis.levels[1:], 1):
                rs.create_datarecord(
                    "TEMP", level=level, forecast=0, data=full * (300.0 - 0.01 * z)
                )
                rs.create_datarecord(
                    "PRES", level=level, forecast=0, data=full * (800.0 - 0.08 * z)
                )

        # PRES is 760, 720, 640 hPa and TEMP 295, 290, 280 K; 2000 hPa is below the ground.
        points = pd.DataFrame(
            {"lon": [20.0] * 3, "lat": [-10.0] * 3, "z": [740.0, 700.0, 2000.0]}
        )
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP", "pressure"], time=time, z_kind="pressure"
            )

        frac = [
            np.log(760 / 740) / np.log(760 / 720),
            np.log(720 / 700) / np.log(720 / 640),
        ]
        expected = [295.0 - 5.0 * frac[0], 290.0 - 10.0 * frac[1]]
        np.testing.assert_allclose(result["TEMP"].iloc[:2], expected, atol=1e-3)
        assert np.isnan(result["TEMP"].iloc[2])
        np.testing.assert_allclose(result["pressure"].iloc[:2], [740.0, 700.0])
        assert np.isnan(result["pressure"].iloc[2])


class TestFlag2RequiresHgts:
    """Pressure-level (flag=2) files require HGTS for AGL/MSL sampling."""

    def test_missing_hgts_raises_for_agl(self, tmp_path):
        path = tmp_path / "no_hgts.arl"
        time = pd.Timestamp("2024-07-18")
        grid = make_test_grid()
        vaxis = PressureAxis(levels=[0.0, 900.0, 800.0])
        terrain = np.full((grid.ny, grid.nx), 100.0, dtype=np.float32)
        temp = np.full((grid.ny, grid.nx), 280.0, dtype=np.float32)

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
            rs = arl.create_recordset(time)
            rs.create_datarecord("SHGT", level=0, forecast=0, data=terrain)
            for i in range(3):
                rs.create_datarecord("TEMP", level=i, forecast=0, data=temp)

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [500.0]})
        with File(path) as arl, pytest.raises(ValueError, match="HGTS"):
            sample_points(
                arl, points, ["TEMP"], time=time, z_kind="agl", file_levels=True
            )

    def test_missing_hgts_raises_for_msl(self, tmp_path):
        path = tmp_path / "no_hgts.arl"
        time = pd.Timestamp("2024-07-18")
        grid = make_test_grid()
        vaxis = PressureAxis(levels=[0.0, 900.0, 800.0])
        terrain = np.full((grid.ny, grid.nx), 100.0, dtype=np.float32)
        temp = np.full((grid.ny, grid.nx), 280.0, dtype=np.float32)

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
            rs = arl.create_recordset(time)
            rs.create_datarecord("SHGT", level=0, forecast=0, data=terrain)
            for i in range(3):
                rs.create_datarecord("TEMP", level=i, forecast=0, data=temp)

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [500.0]})
        with File(path) as arl, pytest.raises(ValueError, match="HGTS"):
            sample_points(
                arl, points, ["TEMP"], time=time, z_kind="msl", file_levels=True
            )


def write_high_ground_pressure_file(path, *, time: pd.Timestamp, prss: bool = True):
    """
    Pressure-level (flag=2) file over high ground, as NOAA's are (#214).

    Levels [0, 1000, 900, 800] hPa (level 0 holds no pressure); PRSS 950 hPa,
    so the 1000 hPa level is below the ground and holds a value the model
    extrapolated (TEMP 301 K). T02M 293 K at the ground; TEMP 290, 280 K at 900
    and 800 hPa.
    """
    grid = make_test_grid()
    vertical_axis = PressureAxis(levels=[0.0, 1000.0, 900.0, 800.0])
    field = np.ones((grid.ny, grid.nx), dtype=np.float32)
    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=field * 500.0)
        if prss:
            rs.create_datarecord("PRSS", level=0, forecast=0, data=field * 950.0)
        rs.create_datarecord("T02M", level=0, forecast=0, data=field * 293.0)
        for level, temp in zip((1, 2, 3), (301.0, 290.0, 280.0), strict=True):
            rs.create_datarecord("TEMP", level=level, forecast=0, data=field * temp)


class TestPressureTargets:
    """
    At pressures the column starts at the ground and is read in ln p (#214).

    The height rule, applied to pressures: levels at or below the ground are
    left out, a point below the ground is NaN, and values between levels are
    linear in ln p.
    """

    TIME = pd.Timestamp("2024-07-18")

    def _sample(self, path, z, variables=("TEMP", "pressure")):
        points = pd.DataFrame({"lon": [20.0] * len(z), "lat": [-10.0] * len(z), "z": z})
        return sample_points(
            path, points, list(variables), time=self.TIME, z_kind="pressure"
        )

    def test_below_the_ground_is_nan(self, tmp_path):
        path = tmp_path / "high.arl"
        write_high_ground_pressure_file(path, time=self.TIME)
        # 960 and 1000 hPa are under the ground (PRSS 950): no extrapolated 301 K.
        result = self._sample(path, [960.0, 1000.0])
        assert result["TEMP"].isna().all()
        assert result["pressure"].isna().all()

    def test_at_the_ground_is_the_ground_value(self, tmp_path):
        path = tmp_path / "high.arl"
        write_high_ground_pressure_file(path, time=self.TIME)
        result = self._sample(path, [950.0])
        np.testing.assert_allclose(result["TEMP"], [293.0], atol=1e-4)
        np.testing.assert_allclose(result["pressure"], [950.0], atol=1e-4)

    def test_between_the_ground_and_the_first_level_above_it(self, tmp_path):
        path = tmp_path / "high.arl"
        write_high_ground_pressure_file(path, time=self.TIME)
        result = self._sample(path, [920.0])
        frac = np.log(950.0 / 920.0) / np.log(950.0 / 900.0)
        np.testing.assert_allclose(
            result["TEMP"], [293.0 + frac * (290.0 - 293.0)], atol=1e-4
        )

    def test_between_levels_is_linear_in_ln_p(self, tmp_path):
        path = tmp_path / "high.arl"
        write_high_ground_pressure_file(path, time=self.TIME)
        result = self._sample(path, [850.0])
        frac = np.log(900.0 / 850.0) / np.log(900.0 / 800.0)  # 0.485, not 0.5
        np.testing.assert_allclose(
            result["TEMP"], [290.0 + frac * (280.0 - 290.0)], atol=1e-4
        )
        np.testing.assert_allclose(result["pressure"], [850.0])

    def test_above_the_top_is_nan(self, tmp_path):
        path = tmp_path / "high.arl"
        write_high_ground_pressure_file(path, time=self.TIME)
        result = self._sample(path, [700.0], variables=("TEMP",))
        assert result["TEMP"].isna().all()

    def test_requires_prss(self, tmp_path):
        path = tmp_path / "no_prss.arl"
        write_high_ground_pressure_file(path, time=self.TIME, prss=False)
        with pytest.raises(ValueError, match="PRSS"):
            self._sample(path, [850.0], variables=("TEMP",))

    def test_native_levels_keep_the_stored_values(self, tmp_path):
        path = tmp_path / "high.arl"
        write_high_ground_pressure_file(path, time=self.TIME)
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [1.0]})
        result = sample_points(path, points, ["TEMP"], time=self.TIME, z_kind="native")
        np.testing.assert_allclose(result["TEMP"], [301.0])


def test_a_misspelled_variable_lists_the_variables_the_file_holds(tmp_path):
    path = tmp_path / "met.arl"
    time = pd.Timestamp("2024-07-18")
    write_sampling_file(path, time=time)
    points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [850.0]})

    with pytest.raises(ValueError, match=r"'TMEP' is not in the met.*holds: .*TEMP"):
        sample_points(path, points, ["TEMP", "TMEP"], time=time, z_kind="pressure")


class TestTerrainRequired:
    """A file without SHGT raises the documented ValueError where terrain is needed (#107)."""

    def test_pressure_levels_at_heights(self, tmp_path):
        path = tmp_path / "no_shgt.arl"
        time = pd.Timestamp("2024-07-18")
        grid = make_test_grid()
        vaxis = PressureAxis(levels=[0.0, 1000.0, 900.0])
        field = np.full((grid.ny, grid.nx), 280.0, dtype=np.float32)

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
            rs = arl.create_recordset(time)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=field + 700.0)
            for i in (1, 2):
                rs.create_datarecord("HGTS", level=i, forecast=0, data=field * i)
                rs.create_datarecord("TEMP", level=i, forecast=0, data=field)

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [500.0]})
        for z_kind in ("agl", "msl"):
            with File(path) as arl, pytest.raises(ValueError, match="SHGT"):
                sample_points(
                    arl, points, ["TEMP"], time=time, z_kind=z_kind, file_levels=True
                )

    def test_sigma_at_msl(self, tmp_path):
        path = tmp_path / "no_shgt.arl"
        time = pd.Timestamp("2024-07-18")
        grid = make_test_grid()
        vaxis = SigmaAxis(levels=[1.0, 0.99, 0.95])
        field = np.full((grid.ny, grid.nx), 280.0, dtype=np.float32)

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
            rs = arl.create_recordset(time)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=field + 570.0)
            for i in (1, 2):
                rs.create_datarecord("TEMP", level=i, forecast=0, data=field)

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [1500.0]})
        with File(path) as arl, pytest.raises(ValueError, match="SHGT.*z_kind='agl'"):
            sample_points(
                arl, points, ["TEMP"], time=time, z_kind="msl", file_levels=True
            )


class TestSigmaHypsometricSampling:
    """Sigma/hybrid files use hypsometric integration for AGL/MSL (no HGTS)."""

    def test_sigma_agl_matches_hypsometric(self, tmp_path):
        path = tmp_path / "sigma.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sigma_hybrid_sampling_file(path, time=time, kind="sigma")

        agl = _FIXTURE_AGL

        # Sample at the second level's AGL height → should return that level's TEMP
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [float(agl[1])]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="agl", file_levels=True
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], 290.0, atol=1e-3)

    def test_sigma_msl_matches_hypsometric_plus_terrain(self, tmp_path):
        path = tmp_path / "sigma.arl"
        time = pd.Timestamp("2024-07-18 00:00")
        write_sigma_hybrid_sampling_file(path, time=time, kind="sigma")

        agl = _FIXTURE_AGL
        # terrain = 100m
        z_msl = float(agl[1]) + 100.0

        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [z_msl]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="msl", file_levels=True
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], 290.0, atol=1e-3)


# --- sigma files with PRES, humidity and a 2 m temperature, as HRRR's (HYSPLIT's prfsig) ---

_COLUMN_TIME = pd.Timestamp("2021-01-15 03:00")
# A point on the fixture grid's first cell; every field is uniform.
_COLUMN_POINT = {"lon": 20.0, "lat": -10.0}
_PRSS, _T02M, _SHGT, _U10M = 850.0, 285.0, 1300.0, 2.0
# Levels 1 to 3. PRES differs from the nominal sigma * PRSS (841.5, 807.5, 765).
_PRES = [838.0, 800.0, 760.0]
_TEMP = [283.0, 280.0, 277.0]
_SPHU = [0.008, 0.006, 0.004]
_RELH = [80.0, 60.0, 40.0]
_UWND = [5.0, 6.0, 7.0]
_WWND = [0.1, 0.2, 0.3]
_TKE = [1.0, 2.0, 4.0]


@writes_small_uniform_fields
def write_column_file(
    path,
    *,
    axis=None,
    pres=True,
    humidity: str | None = "SPHU",
    t02m=True,
    pres_values=_PRES,
    source="TEST",
    tken=False,
):
    """A sigma file shaped like HRRR's: surface fields at level 0, PRES/TEMP/... on 1-3."""
    grid = make_test_grid()
    axis = axis if axis is not None else SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9])

    def field(value):
        return np.full((grid.ny, grid.nx), value, dtype=np.float32)

    with File(path, mode="w", source=source, grid=grid, vertical_axis=axis) as arl:
        rs = arl.create_recordset(_COLUMN_TIME)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=field(_SHGT))
        rs.create_datarecord("PRSS", level=0, forecast=0, data=field(_PRSS))
        if t02m:
            rs.create_datarecord("T02M", level=0, forecast=0, data=field(_T02M))
        rs.create_datarecord("U10M", level=0, forecast=0, data=field(_U10M))
        for k in range(3):
            level = k + 1
            rs.create_datarecord("TEMP", level=level, forecast=0, data=field(_TEMP[k]))
            if pres:
                rs.create_datarecord(
                    "PRES", level=level, forecast=0, data=field(pres_values[k])
                )
            if humidity == "SPHU":
                rs.create_datarecord(
                    "SPHU", level=level, forecast=0, data=field(_SPHU[k])
                )
            elif humidity == "RELH":
                rs.create_datarecord(
                    "RELH", level=level, forecast=0, data=field(_RELH[k])
                )
            rs.create_datarecord("UWND", level=level, forecast=0, data=field(_UWND[k]))
            rs.create_datarecord("WWND", level=level, forecast=0, data=field(_WWND[k]))
            if tken:
                for name in ("TKEN", "TKEU"):
                    rs.create_datarecord(
                        name, level=level, forecast=0, data=field(_TKE[k])
                    )


#: The ``z_kind`` values ``file_levels`` applies to.
HEIGHTS = ("agl", "msl")


def _sample_column(path, variables, z, z_kind="agl"):
    points = pd.DataFrame(
        {**{k: [v] * len(z) for k, v in _COLUMN_POINT.items()}, "z": z}
    )
    return sample_points(
        path, points, variables, z_kind=z_kind, file_levels=z_kind in HEIGHTS
    )


def _esat(t):
    """HYSPLIT's CALCESAT, hPa."""
    return np.exp(21.4 - 5351.0 / t)


class TestFirstLevelBelowGround:
    """
    A sigma column whose first level is below the ground (#106).

    Level 1's PRES (851 hPa) is above PRSS (850 hPa), so HYSPLIT's prfsig puts it
    a few meters below the ground; it walks the layers in level order, so the
    first layer (ground to level 1) holds no height and a point between the
    ground and level 2 is interpolated between levels 1 and 2. HRRR files have
    such cells (PRSS is packed to about 1 hPa).
    """

    PRES = [851.0, 800.0, 760.0]
    TV = [_T02M * (1 + 0.61 * _SPHU[0])] + [
        t * (1 + 0.61 * q) for t, q in zip(_TEMP, _SPHU, strict=True)
    ]
    Z = _ground_up_agl([_PRSS, *PRES], TV)

    def _between_levels_1_and_2(self, z, values):
        frac = (z - self.Z[1]) / (self.Z[2] - self.Z[1])
        return values[0] + frac * (values[1] - values[0])

    def test_level_one_is_below_the_ground(self):
        assert self.Z[1] < 0.0 < self.Z[2]

    def test_values_come_from_levels_one_and_two(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path, pres_values=self.PRES)
        z = [0.25 * self.Z[2], 0.75 * self.Z[2], self.Z[2]]
        result = _sample_column(path, ["TEMP", "UWND", "WWND"], z)
        for name, values in (("TEMP", _TEMP), ("UWND", _UWND), ("WWND", _WWND)):
            expected = [self._between_levels_1_and_2(h, values) for h in z]
            np.testing.assert_allclose(result[name], expected, atol=2e-3)

    def test_pressure_is_ln_p_between_levels_one_and_two(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path, pres_values=self.PRES)
        z = 0.5 * self.Z[2]
        result = _sample_column(path, ["PRES", "pressure"], [z])
        ln_p = self._between_levels_1_and_2(z, np.log(self.PRES))
        np.testing.assert_allclose(result["PRES"], [np.exp(ln_p)], atol=2e-3)
        np.testing.assert_allclose(result["pressure"], [np.exp(ln_p)], atol=2e-3)

    def test_above_level_two_is_unchanged(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path, pres_values=self.PRES)
        z = 0.5 * (self.Z[2] + self.Z[3])
        result = _sample_column(path, ["TEMP"], [z])
        frac = (z - self.Z[2]) / (self.Z[3] - self.Z[2])
        expected = _TEMP[1] + frac * (_TEMP[2] - _TEMP[1])
        np.testing.assert_allclose(result["TEMP"], [expected], atol=2e-3)


class TestSigmaColumnAsHysplit:
    """
    Sigma heights as HYSPLIT's prfsig finds them (#66).

    From the ground (PRSS, T02M) through PRES with the virtual temperature;
    below level 1 values come from the ground.
    """

    # By hand: virtual temperatures T (1 + 0.61 q), the ground's with level 1's q.
    TV = [_T02M * (1 + 0.61 * _SPHU[0])] + [
        t * (1 + 0.61 * q) for t, q in zip(_TEMP, _SPHU, strict=True)
    ]
    Z = _ground_up_agl([_PRSS, *_PRES], TV)

    def test_heights_come_from_pres_with_virtual_temperature(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path)
        # At each level's height, TEMP is that level's value (just below the top one).
        result = _sample_column(
            path, ["TEMP"], [self.Z[1], self.Z[2], self.Z[3] - 1e-6]
        )
        np.testing.assert_allclose(result["TEMP"], _TEMP, atol=1e-3)

    def test_msl_adds_terrain(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path)
        result = _sample_column(path, ["TEMP"], [self.Z[2] + _SHGT], z_kind="msl")
        np.testing.assert_allclose(result["TEMP"], [_TEMP[1]], atol=1e-3)

    def test_relative_humidity_gives_virtual_temperature(self, tmp_path):
        # HYSPLIT's CALCSP: q = 0.622 * (RH/100 * esat(T)) / p, with the level's PRES;
        # the ground uses its own T and PRSS with level 1's RH.
        path = tmp_path / "column.arl"
        write_column_file(path, humidity="RELH")
        q = [
            0.622 * (rh / 100 * _esat(t)) / p
            for rh, t, p in zip(_RELH, _TEMP, _PRES, strict=True)
        ]
        q0 = 0.622 * (_RELH[0] / 100 * _esat(_T02M)) / _PRSS
        tv = [_T02M * (1 + 0.61 * q0)] + [
            t * (1 + 0.61 * qk) for t, qk in zip(_TEMP, q, strict=True)
        ]
        z = _ground_up_agl([_PRSS, *_PRES], tv)
        result = _sample_column(path, ["TEMP", "pressure"], [z[1], z[2]])
        np.testing.assert_allclose(result["TEMP"], [_TEMP[0], _TEMP[1]], atol=1e-3)
        # The ground's q (8.1 g/kg, not level 1's 7.2) moves every height by 3 cm,
        # which the pressure at a level's height shows (0.003 hPa).
        np.testing.assert_allclose(result["pressure"], _PRES[:2], rtol=1e-6)

    def test_without_humidity_heights_are_dry(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path, humidity=None)
        z = _ground_up_agl([_PRSS, *_PRES], [_T02M, *_TEMP])
        result = _sample_column(path, ["TEMP"], [z[1], z[2]])
        np.testing.assert_allclose(result["TEMP"], [_TEMP[0], _TEMP[1]], atol=1e-3)

    def test_without_t02m_the_ground_is_level_one_brought_down_adiabatically(
        self, tmp_path
    ):
        # HYSPLIT's PRFSFCT: T_ground = T1 * sigma1 ** -0.286.
        path = tmp_path / "column.arl"
        write_column_file(path, t02m=False)
        t_ground = _TEMP[0] * 0.99**-0.286
        tv = [t_ground * (1 + 0.61 * _SPHU[0])] + self.TV[1:]
        z = _ground_up_agl([_PRSS, *_PRES], tv)
        result = _sample_column(path, ["TEMP"], [0.0, z[1], z[2]])
        np.testing.assert_allclose(
            result["TEMP"], [t_ground, _TEMP[0], _TEMP[1]], atol=1e-3
        )

    def test_below_level_one_values_come_from_the_ground(self, tmp_path):
        # Halfway between the ground and level 1: TEMP from T02M, PRES (as ln p) from
        # PRSS, UWND from U10M, WWND from 0, SPHU stays at level 1's value.
        path = tmp_path / "column.arl"
        write_column_file(path)
        variables = ["TEMP", "PRES", "pressure", "UWND", "WWND", "SPHU"]
        result = _sample_column(path, variables, [0.5 * self.Z[1], 0.0]).iloc[0]
        p_half = np.exp(0.5 * (np.log(_PRSS) + np.log(_PRES[0])))
        np.testing.assert_allclose(result["TEMP"], 0.5 * (_T02M + _TEMP[0]), atol=1e-3)
        np.testing.assert_allclose(result["PRES"], p_half, rtol=1e-6)
        np.testing.assert_allclose(result["pressure"], p_half, rtol=1e-6)
        np.testing.assert_allclose(result["UWND"], 0.5 * (_U10M + _UWND[0]), atol=1e-4)
        np.testing.assert_allclose(result["WWND"], 0.5 * _WWND[0], atol=1e-5)
        np.testing.assert_allclose(result["SPHU"], _SPHU[0], atol=1e-6)

    def test_at_the_ground_values_are_the_surface_fields(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path)
        result = _sample_column(path, ["TEMP", "PRES", "pressure"], [0.0]).iloc[0]
        np.testing.assert_allclose(
            [result["TEMP"], result["PRES"], result["pressure"]],
            [_T02M, _PRSS, _PRSS],
            rtol=1e-6,
        )

    def test_pres_is_interpolated_as_ln_p_between_levels(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path)
        z_mid = 0.5 * (self.Z[2] + self.Z[3])
        result = _sample_column(path, ["PRES", "TEMP"], [z_mid]).iloc[0]
        np.testing.assert_allclose(
            result["PRES"], np.sqrt(_PRES[1] * _PRES[2]), rtol=1e-6
        )
        np.testing.assert_allclose(
            result["TEMP"], 0.5 * (_TEMP[1] + _TEMP[2]), atol=1e-3
        )

    def test_virtual_pressure_at_heights_is_pres(self, tmp_path):
        # #64/#65: the virtual "pressure" was NaN at AGL/MSL heights on sigma files.
        path = tmp_path / "column.arl"
        write_column_file(path)
        z_mid = 0.5 * (self.Z[1] + self.Z[2])
        expected = [_PRES[0], np.sqrt(_PRES[0] * _PRES[1]), _PRES[2]]
        agl = _sample_column(path, ["pressure"], [self.Z[1], z_mid, self.Z[3] - 1e-6])
        msl = _sample_column(
            path,
            ["pressure"],
            [self.Z[1] + _SHGT, z_mid + _SHGT, self.Z[3] - 1e-6 + _SHGT],
            z_kind="msl",
        )
        np.testing.assert_allclose(agl["pressure"], expected, rtol=1e-6)
        np.testing.assert_allclose(msl["pressure"], expected, rtol=1e-6)

    def test_virtual_pressure_at_native_levels(self, tmp_path):
        # #64: z_kind="native" raised for the virtual pressure on sigma files.
        path = tmp_path / "column.arl"
        write_column_file(path)
        result = _sample_column(path, ["pressure"], [0.0, 1.0, 1.5], z_kind="native")
        np.testing.assert_allclose(
            result["pressure"],
            [_PRSS, _PRES[0], np.sqrt(_PRES[0] * _PRES[1])],
            rtol=1e-6,
        )

    def test_pressure_targets_use_pres(self, tmp_path):
        # Between PRES of levels 1 and 2 TEMP is linear in ln p (#214).
        path = tmp_path / "column.arl"
        write_column_file(path)
        target = 0.5 * (_PRES[0] + _PRES[1])
        result = _sample_column(path, ["TEMP"], [target], z_kind="pressure")
        frac = np.log(_PRES[0] / target) / np.log(_PRES[0] / _PRES[1])
        np.testing.assert_allclose(
            result["TEMP"], [_TEMP[0] + frac * (_TEMP[1] - _TEMP[0])], atol=1e-3
        )

    def test_without_pres_heights_use_the_nominal_sigma_pressure(self, tmp_path):
        path = tmp_path / "column.arl"
        write_column_file(path, pres=False)
        nominal = [_PRSS * s for s in (0.99, 0.95, 0.9)]
        z = _ground_up_agl([_PRSS, *nominal], self.TV)
        result = _sample_column(path, ["TEMP", "pressure"], [z[1], z[2]])
        np.testing.assert_allclose(result["TEMP"], [_TEMP[0], _TEMP[1]], atol=1e-3)
        np.testing.assert_allclose(
            result["pressure"], [nominal[0], nominal[1]], rtol=1e-6
        )

    def test_hybrid_ignores_pres(self, tmp_path):
        # HYSPLIT's prfecm takes a hybrid level's pressure from the levels, not PRES.
        path = tmp_path / "hybrid.arl"
        write_column_file(path, axis=HybridAxis(levels=[1.0, 0.99, 0.95, 0.9]))
        nominal = [_PRSS * s for s in (0.99, 0.95, 0.9)]
        z = _ground_up_agl([_PRSS, *nominal], self.TV)
        result = _sample_column(path, ["TEMP", "pressure"], [z[1], z[2]])
        np.testing.assert_allclose(result["TEMP"], [_TEMP[0], _TEMP[1]], atol=1e-3)
        np.testing.assert_allclose(
            result["pressure"], [nominal[0], nominal[1]], rtol=1e-6
        )

    def test_hybrid_ground_temperature_uses_level_one_over_prss(self, tmp_path):
        # prfecm brings level 1 down with its pressure over PRSS (ESG(1)), here
        # (floor 100 hPa + 0.8 * 850) / 850.
        path = tmp_path / "hybrid.arl"
        write_column_file(
            path, axis=HybridAxis(levels=[1.0, 100.8, 100.7, 100.6]), t02m=False
        )
        p1 = 100.0 + 0.8 * _PRSS
        t_ground = _TEMP[0] * (p1 / _PRSS) ** -0.286
        result = _sample_column(path, ["TEMP"], [0.0])
        np.testing.assert_allclose(result["TEMP"], [t_ground], atol=1e-3)


#: A WRF (flag 5) axis: eta levels, model top 50 hPa. Without WRF's hybrid
#: coefficients HYSPLIT's metini sends such a file to prfsig, as a sigma file.
_WRF_AXIS = WrfAxis(levels=[1.0, 0.99, 0.95, 0.9], offset=50.0)


class TestWrfColumnAsHysplit:
    """WRF heights as HYSPLIT's prfsig finds them: the sigma recipe, with PRES."""

    def test_samples_as_a_sigma_file_with_pres(self, tmp_path):
        # The same fields as a sigma file: every value at every height agrees,
        # below level 1 (from the ground values) and between levels (ln p).
        sigma, wrf = tmp_path / "sigma.arl", tmp_path / "wrf.arl"
        write_column_file(sigma)
        write_column_file(wrf, axis=_WRF_AXIS)
        variables = ["TEMP", "PRES", "pressure", "UWND", "WWND", "SPHU"]
        z = TestSigmaColumnAsHysplit.Z
        heights = [0.0, 0.5 * z[1], z[1], 0.5 * (z[2] + z[3]), z[3] - 1e-6]
        for z_kind, offset in (("agl", 0.0), ("msl", _SHGT)):
            targets = [h + offset for h in heights]
            pd.testing.assert_frame_equal(
                _sample_column(wrf, variables, targets, z_kind=z_kind),
                _sample_column(sigma, variables, targets, z_kind=z_kind),
            )
        result = _sample_column(wrf, ["TEMP"], [z[1], z[2], z[3] - 1e-6])
        np.testing.assert_allclose(result["TEMP"], _TEMP, atol=1e-3)

    def test_ground_and_pres_at_pressures_and_native_levels(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_column_file(path, axis=_WRF_AXIS)
        target = 0.5 * (_PRSS + _PRES[0])
        by_p = _sample_column(path, ["TEMP"], [target], "pressure")
        frac = np.log(_PRSS / target) / np.log(_PRSS / _PRES[0])  # ln p (#214)
        np.testing.assert_allclose(
            by_p["TEMP"], [_T02M + frac * (_TEMP[0] - _T02M)], atol=1e-3
        )
        native = _sample_column(path, ["pressure"], [0.0, 0.5, 2.0], z_kind="native")
        np.testing.assert_allclose(
            native["pressure"],
            [_PRSS, np.sqrt(_PRSS * _PRES[0]), _PRES[1]],
            rtol=1e-6,
        )

    def test_without_t02m_the_ground_comes_from_level_one_eta(self, tmp_path):
        # PRFSFCT with PSG(1), the first level's eta: T_ground = T1 * 0.99 ** -0.286.
        path = tmp_path / "wrf.arl"
        write_column_file(path, axis=_WRF_AXIS, t02m=False)
        t_ground = _TEMP[0] * 0.99**-0.286
        tv = [t_ground * (1 + 0.61 * _SPHU[0])] + TestSigmaColumnAsHysplit.TV[1:]
        z = _ground_up_agl([_PRSS, *_PRES], tv)
        result = _sample_column(path, ["TEMP"], [0.0, z[1], z[2]])
        np.testing.assert_allclose(
            result["TEMP"], [t_ground, _TEMP[0], _TEMP[1]], atol=1e-3
        )

    def test_z_agl_matches_sample_points(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_column_file(path, axis=_WRF_AXIS)
        ds = arlmet.open_dataset(path)
        z = arlmet.z_agl(ds).isel(time=0, lat=0, lon=0).values
        np.testing.assert_allclose(z, TestSigmaColumnAsHysplit.Z[1:], atol=1e-3)


class TestWrfInterfaces:
    """
    A WRF file's WWND and TKEN are on the layer interfaces, as prfsig's zloop2 reads them (#383).

    Stored level 1 is the ground, level k + 1 the top of layer k: its pressure
    from ZNW = 2 sigma_k - ZNW_{k-1} (1 at the ground), its height from the
    hypsometric equation with the mass level's virtual temperature.
    """

    @staticmethod
    def interfaces(axis):
        """(pressure, height AGL) of stored levels 1-3, transcribed from zloop2."""
        znw, p, z = 1.0, [_PRSS], [0.0]
        for k in (1, 2):
            znw = 2.0 * axis.levels[k] - znw
            p.append(znw * (_PRSS - axis.offset) + axis.offset)
            tv = _TEMP[k - 1] * (1 + 0.61 * _SPHU[k - 1])
            z.append(z[-1] + _RD_OVER_G * tv * np.log(p[-2] / p[-1]))
        return np.array(p), np.array(z)

    @pytest.mark.parametrize(
        "axis",
        [SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9]), _WRF_AXIS],
        ids=["sigma", "wrf"],
    )
    def test_vertical_motion_and_tken_on_interfaces(self, tmp_path, axis):
        path = tmp_path / "awrf.arl"
        write_column_file(path, axis=axis, source="AWRF", tken=True)
        p, z = self.interfaces(axis)
        heights = [0.0, 0.3 * z[1], z[1], 0.5 * (z[1] + z[2])]
        got = _sample_column(path, ["WWND", "TKEN", "TKEU"], heights)
        np.testing.assert_allclose(got["WWND"], np.interp(heights, z, _WWND), atol=1e-5)
        np.testing.assert_allclose(got["TKEN"], np.interp(heights, z, _TKE), atol=1e-4)
        # TKEU stays on the mass levels.
        mass = TestSigmaColumnAsHysplit.Z
        tkeu = _sample_column(path, ["TKEU"], [mass[1], mass[2]])["TKEU"]
        np.testing.assert_allclose(tkeu, _TKE[:2], atol=1e-4)
        # At pressures, ln p between the interfaces; the ground is level 1.
        targets = [p[0], np.sqrt(p[0] * p[1]), p[2]]
        by_p = _sample_column(path, ["WWND"], targets, z_kind="pressure")["WWND"]
        np.testing.assert_allclose(
            by_p, [_WWND[0], 0.5 * (_WWND[0] + _WWND[1]), _WWND[2]], atol=1e-5
        )

    def test_native_levels_start_at_the_ground_value(self, tmp_path):
        path = tmp_path / "awrf.arl"
        write_column_file(path, axis=_WRF_AXIS, source="AWRF", tken=True)
        got = _sample_column(path, ["WWND", "TKEN"], [0.0, 0.5, 1.0, 2.0], "native")
        np.testing.assert_allclose(got["WWND"], [*[_WWND[0]] * 3, _WWND[1]], atol=1e-5)
        np.testing.assert_allclose(got["TKEN"], [*[_TKE[0]] * 3, _TKE[1]], atol=1e-5)

    def test_other_sources_keep_the_mass_levels(self, tmp_path):
        path = tmp_path / "sigma.arl"
        write_column_file(path)
        z = TestSigmaColumnAsHysplit.Z
        got = _sample_column(path, ["WWND"], [0.0, z[1], z[2]])["WWND"]
        np.testing.assert_allclose(got, [0.0, *_WWND[:2]], atol=1e-5)


# --- WRF files: UWND and VWND on WRF's staggered grid, as HYSPLIT reads them (#109) ---


@writes_small_uniform_fields
def write_varying_wrf_file(path, *, source="AWRF", axis=None):
    """
    A WRF-shaped sigma file whose fields vary across the grid.

    Every field is linear in the cell indices, so bilinear interpolation is exact:
    ``UWND`` at level ``k`` is ``_UWND[k - 1] + 0.5 x + 0.1 y`` and ``VWND`` is
    ``-2 + k + 0.2 x + 0.4 y`` at array position ``(x, y)``.
    """
    grid = make_test_grid()
    axis = axis if axis is not None else SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9])
    yy, xx = np.meshgrid(np.arange(grid.ny), np.arange(grid.nx), indexing="ij")

    def field(base, ax=0.0, ay=0.0):
        return (base + ax * xx + ay * yy).astype(np.float32)

    with File(path, mode="w", source=source, grid=grid, vertical_axis=axis) as arl:
        rs = arl.create_recordset(_COLUMN_TIME)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=field(1300.0, 20.0))
        rs.create_datarecord("PRSS", level=0, forecast=0, data=field(850.0, -2.0, 1.0))
        rs.create_datarecord("T02M", level=0, forecast=0, data=field(285.0, 0.3))
        rs.create_datarecord("U10M", level=0, forecast=0, data=field(2.0, 0.2, 0.05))
        rs.create_datarecord("V10M", level=0, forecast=0, data=field(-1.0, 0.1, 0.3))
        for k in range(3):
            level = k + 1
            pres = field(_PRES[k], -2.0, 1.0)
            temp = field(_TEMP[k], 0.3, -0.1)
            rs.create_datarecord("PRES", level=level, forecast=0, data=pres)
            rs.create_datarecord("TEMP", level=level, forecast=0, data=temp)
            rs.create_datarecord("SPHU", level=level, forecast=0, data=field(_SPHU[k]))
            uwnd = field(_UWND[k], 0.5, 0.1)
            vwnd = field(-2.0 + level, 0.2, 0.4)
            rs.create_datarecord("UWND", level=level, forecast=0, data=uwnd)
            rs.create_datarecord("VWND", level=level, forecast=0, data=vwnd)


def _cell_points(xy, z):
    """Points at array positions *xy* of the fixture grid (1 degree, from 20 E, 10 S)."""
    x, y = np.asarray(xy, dtype=float).T
    return pd.DataFrame({"lon": 20.0 + x, "lat": -10.0 + y, "z": z})


class TestWrfStaggeredWinds:
    """
    On an AWRF file UWND is read half a cell east and VWND half a cell north.

    ``arw2arl`` writes WRF's U and V on their staggered grids (column ``i`` of
    UWND is the west face of cell ``i``, row ``j`` of VWND its south face), and
    HYSPLIT's ``metini`` sets ``SUX = SVY = 0.5`` for them.
    """

    XY = [(5.3, 7.6), (0.0, 0.0), (12.0, 3.0), (18.4, 17.9)]

    def test_native_levels_are_read_at_the_staggered_points(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_varying_wrf_file(path)
        result = sample_points(
            path, _cell_points(self.XY, 1.0), ["UWND", "VWND", "TEMP"], z_kind="native"
        )
        x, y = np.asarray(self.XY).T
        np.testing.assert_allclose(
            result["UWND"], _UWND[0] + 0.5 * (x + 0.5) + 0.1 * y, atol=0.01
        )
        np.testing.assert_allclose(
            result["VWND"], -1.0 + 0.2 * x + 0.4 * (y + 0.5), atol=0.01
        )
        np.testing.assert_allclose(
            result["TEMP"], _TEMP[0] + 0.3 * x - 0.1 * y, atol=0.01
        )

    def test_other_sources_are_read_at_the_mass_points(self, tmp_path):
        path = tmp_path / "test.arl"
        write_varying_wrf_file(path, source="TEST")
        result = sample_points(
            path, _cell_points(self.XY, 1.0), ["UWND", "VWND"], z_kind="native"
        )
        x, y = np.asarray(self.XY).T
        np.testing.assert_allclose(
            result["UWND"], _UWND[0] + 0.5 * x + 0.1 * y, atol=0.01
        )
        np.testing.assert_allclose(result["VWND"], -1.0 + 0.2 * x + 0.4 * y, atol=0.01)

    @pytest.mark.parametrize("axis", [None, _WRF_AXIS], ids=["sigma", "wrf"])
    @pytest.mark.parametrize(
        ("z_kind", "z"), [("native", 1.7), ("pressure", 820.0), ("agl", 40.0)]
    )
    def test_whole_column_is_taken_at_the_staggered_point(
        self, tmp_path, axis, z_kind, z
    ):
        # Heights, pressures and the ground's U10M/V10M come from the U (V) point
        # too, as HYSPLIT builds each node's profile and then reads U half a cell
        # east: the same file labelled TEST, sampled there, gives the same.
        wrf, test = tmp_path / "wrf.arl", tmp_path / "test.arl"
        write_varying_wrf_file(wrf, axis=axis)
        write_varying_wrf_file(test, source="TEST", axis=axis)
        heights = [z, 0.3 * z] if z_kind == "agl" else [z, z]
        points = _cell_points(self.XY[:2], heights)
        result = sample_points(
            wrf, points, ["UWND", "VWND"], z_kind=z_kind, file_levels=z_kind in HEIGHTS
        )
        for name, (dx, dy) in (("UWND", (0.5, 0.0)), ("VWND", (0.0, 0.5))):
            moved = [(x + dx, y + dy) for x, y in self.XY[:2]]
            expected = sample_points(
                test,
                _cell_points(moved, heights),
                [name],
                z_kind=z_kind,
                file_levels=z_kind in HEIGHTS,
            )
            np.testing.assert_allclose(result[name], expected[name], rtol=1e-6)
            assert np.isfinite(result[name]).all()

    def test_msl_targets_stay_relative_to_the_ground_at_the_point(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_varying_wrf_file(path)
        xy = self.XY[:3]
        shgt = 1300.0 + 20.0 * np.asarray(xy)[:, 0]
        agl = sample_points(
            path,
            _cell_points(xy, 40.0),
            ["UWND", "VWND"],
            z_kind="agl",
            file_levels=True,
        )
        msl = sample_points(
            path,
            _cell_points(xy, 40.0 + shgt),
            ["UWND", "VWND"],
            z_kind="msl",
            file_levels=True,
        )
        np.testing.assert_allclose(msl["UWND"], agl["UWND"], rtol=1e-5)
        np.testing.assert_allclose(msl["VWND"], agl["VWND"], rtol=1e-5)

    def test_nearest_takes_the_mean_of_the_cells_faces(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_varying_wrf_file(path)
        result = sample_points(
            path,
            _cell_points([(5.3, 7.6)], 1.0),
            ["UWND", "VWND", "TEMP"],
            z_kind="native",
            method="nearest",
        )
        # The nearest cell is (5, 8); its faces are U columns 5 and 6, V rows 8 and 9.
        np.testing.assert_allclose(
            result["UWND"], [_UWND[0] + 0.5 * 5.5 + 0.1 * 8], atol=0.01
        )
        np.testing.assert_allclose(
            result["VWND"], [-1.0 + 0.2 * 5 + 0.4 * 8.5], atol=0.01
        )
        np.testing.assert_allclose(
            result["TEMP"], [_TEMP[0] + 0.3 * 5 - 0.1 * 8], atol=0.01
        )

    def test_last_column_and_row_have_no_staggered_wind(self, tmp_path):
        # The file holds no U point east of the last column, nor V north of the last row.
        path = tmp_path / "wrf.arl"
        write_varying_wrf_file(path)
        xy = [(19.0, 5.0), (5.0, 19.0), (18.5, 18.5)]
        for method in ("linear", "nearest"):
            result = sample_points(
                path,
                _cell_points(xy, 1.0),
                ["UWND", "VWND", "TEMP"],
                z_kind="native",
                method=method,
            )
            np.testing.assert_array_equal(
                np.isnan(result["UWND"]), [True, False, False]
            )
            np.testing.assert_array_equal(
                np.isnan(result["VWND"]), [False, True, False]
            )
            assert np.isfinite(result["TEMP"]).all()

    def test_points_off_the_mass_grid_are_nan(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_varying_wrf_file(path)
        result = sample_points(
            path,
            _cell_points([(-0.4, 5.0), (5.0, -0.4)], 1.0),
            ["UWND", "VWND"],
            z_kind="native",
        )
        assert np.isnan(result["UWND"]).all()
        assert np.isnan(result["VWND"]).all()


# --- mass-coupled WRF files: winds decoupled and THET as temperature, as HYSPLIT's metinp (#108) ---


@writes_small_uniform_fields
def write_coupled_wrf_file(
    path, *, source="AWRF", coupled=True, map_factors=("MSFU", "MSFV", "MSFT")
):
    """
    A WRF file shaped like arw2arl's mass-coupled output: THET, not TEMP; winds times mass.

    The column mass and map factors vary across the grid, so decoupling before or
    after interpolation gives different values.
    """
    grid = make_test_grid()
    axis = SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9])
    yy, xx = np.meshgrid(np.arange(grid.ny), np.arange(grid.nx), indexing="ij")

    def field(values):
        return np.asarray(values, dtype=np.float32)

    surface = {
        "SHGT": 1300.0 + 20.0 * xx,
        "PRSS": 850.0 - 2.0 * xx + 1.0 * yy,
        "T02M": 285.0 + 0.3 * xx,
        "U10M": 2.0 + 0.2 * xx,
        "V10M": -1.0 + 0.3 * yy,
        "MSFU": 1.0 + 0.01 * xx + 0.002 * yy,
        "MSFV": 1.0 + 0.003 * xx + 0.012 * yy,
        "MSFT": 1.0 + 0.005 * (xx + yy),
    }
    if coupled:
        surface["MUU0"] = 80000.0 + 900.0 * xx**1.5 + 200.0 * yy
        surface["MUV0"] = 80000.0 + 300.0 * xx + 700.0 * yy**1.5
    with File(path, mode="w", source=source, grid=grid, vertical_axis=axis) as arl:
        rs = arl.create_recordset(_COLUMN_TIME)
        for name, values in surface.items():
            if name.startswith("MSF") and name not in map_factors:
                continue
            rs.create_datarecord(name, level=0, forecast=0, data=field(values))
        for k in range(3):
            level = k + 1
            pres = _PRES[k] - 2.0 * xx + 1.0 * yy
            rs.create_datarecord("PRES", level=level, forecast=0, data=field(pres))
            theta = (_TEMP[k] + 0.3 * xx) * (1000.0 / pres) ** 0.286
            rs.create_datarecord("THET", level=level, forecast=0, data=field(theta))
            rs.create_datarecord(
                "SPHU", level=level, forecast=0, data=field(_SPHU[k] + 0 * xx)
            )
            uwnd = (_UWND[k] + 0.5 * xx) * (surface.get("MUU0", 1.0) / surface["MSFU"])
            vwnd = (-2.0 + level + 0.4 * yy) * (
                surface.get("MUV0", 1.0) / surface["MSFV"]
            )
            wwnd = _WWND[k] * 100.0 / surface["MSFT"]
            rs.create_datarecord("UWND", level=level, forecast=0, data=field(uwnd))
            rs.create_datarecord("VWND", level=level, forecast=0, data=field(vwnd))
            rs.create_datarecord("WWND", level=level, forecast=0, data=field(wwnd))


def _stored(path, level, name):
    """A field as the file stores it (after packing), full grid."""
    with File(path) as arl:
        return arl[arl.times[0]][(level, name)].read().astype(np.float64)


def _bilinear(values, x, y):
    """Bilinear interpolation of a (ny, nx) array at array position (x, y)."""
    i, j = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - i, y - j
    return (
        (1 - fx) * (1 - fy) * values[j, i]
        + fx * (1 - fy) * values[j, i + 1]
        + (1 - fx) * fy * values[j + 1, i]
        + fx * fy * values[j + 1, i + 1]
    )


class TestWrfMassCoupled:
    """
    On a mass-coupled WRF file HYSPLIT decouples the winds and uses THET with PRES.

    ``metinp.f``: ``UWND * MSFU / MUU0``, ``VWND * MSFV / MUV0``, ``WWND * MSFT /
    100`` at each grid point when ``MUU0`` and ``MUV0`` are in an ``AWRF`` file,
    and ``THET * (PRES / 1000) ** 0.286`` as the temperature.
    """

    XY = [(5.3, 7.6), (12.0, 3.0), (0.0, 0.0)]

    def _expected(self, path, level, name, x, y):
        factor, mass, (dx, dy) = {
            "UWND": ("MSFU", "MUU0", (0.5, 0.0)),
            "VWND": ("MSFV", "MUV0", (0.0, 0.5)),
            "WWND": ("MSFT", None, (0.0, 0.0)),
        }[name]
        divisor = 100.0 if mass is None else _stored(path, 0, mass)
        node = _stored(path, level, name) * _stored(path, 0, factor) / divisor
        return _bilinear(node, x + dx, y + dy)

    def test_winds_are_decoupled_at_the_grid_points(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_coupled_wrf_file(path)
        result = sample_points(
            path, _cell_points(self.XY, 2.0), ["UWND", "VWND", "WWND"], z_kind="native"
        )
        for name in ("UWND", "VWND", "WWND"):
            expected = [self._expected(path, 2, name, x, y) for x, y in self.XY]
            np.testing.assert_allclose(result[name], expected, rtol=1e-5)
        x, y = np.asarray(self.XY).T
        np.testing.assert_allclose(
            result["UWND"], _UWND[1] + 0.5 * (x + 0.5), atol=0.05
        )
        np.testing.assert_allclose(result["WWND"], _WWND[1], atol=1e-3)

    def test_temperature_comes_from_thet_and_pres(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_coupled_wrf_file(path)
        result = sample_points(
            path, _cell_points(self.XY, 1.0), ["TEMP"], z_kind="native"
        )
        node = _stored(path, 1, "THET") * (_stored(path, 1, "PRES") / 1000.0) ** 0.286
        expected = [_bilinear(node, x, y) for x, y in self.XY]
        np.testing.assert_allclose(result["TEMP"], expected, rtol=1e-6)
        x = np.asarray(self.XY)[:, 0]
        np.testing.assert_allclose(result["TEMP"], _TEMP[0] + 0.3 * x, atol=0.05)

    def test_heights_use_the_temperature_from_thet(self, tmp_path):
        # The same file with TEMP written in place of THET samples the same at heights.
        coupled, plain = tmp_path / "wrf.arl", tmp_path / "plain.arl"
        write_coupled_wrf_file(coupled)
        temps = [
            _stored(coupled, k, "THET")
            * (_stored(coupled, k, "PRES") / 1000.0) ** 0.286
            for k in (1, 2, 3)
        ]
        with (
            File(coupled) as src,
            File(
                plain,
                mode="w",
                source="TEST",
                grid=src.grid,
                vertical_axis=src.vertical_axis,
            ) as dst,
        ):
            rs = dst.create_recordset(_COLUMN_TIME)
            for record in src[src.times[0]].records:
                name = "TEMP" if record.variable == "THET" else record.variable
                data = temps[record.level - 1] if name == "TEMP" else record.read()
                rs.create_datarecord(
                    name, level=record.level, forecast=0, data=np.float32(data)
                )
        points = _cell_points(self.XY[:2], [30.0, 300.0])
        got = sample_points(
            coupled, points, ["TEMP", "pressure"], z_kind="agl", file_levels=True
        )
        want = sample_points(
            plain, points, ["TEMP", "pressure"], z_kind="agl", file_levels=True
        )
        np.testing.assert_allclose(got["TEMP"], want["TEMP"], atol=2e-3)
        np.testing.assert_allclose(got["pressure"], want["pressure"], atol=2e-3)

    def test_ground_winds_are_not_divided(self, tmp_path):
        # U10M is a plain wind: at the ground UWND is U10M at the U point.
        path = tmp_path / "wrf.arl"
        write_coupled_wrf_file(path)
        result = sample_points(
            path,
            _cell_points(self.XY[:2], 0.0),
            ["UWND"],
            z_kind="agl",
            file_levels=True,
        )
        expected = [
            _bilinear(_stored(path, 0, "U10M"), x + 0.5, y) for x, y in self.XY[:2]
        ]
        np.testing.assert_allclose(result["UWND"], expected, rtol=1e-5)

    @pytest.mark.parametrize(
        ("source", "coupled"),
        [("AWRF", False), ("TEST", True)],
        ids=["no-mass", "not-awrf"],
    )
    def test_other_files_keep_the_stored_winds(self, tmp_path, source, coupled):
        path = tmp_path / "wrf.arl"
        write_coupled_wrf_file(path, source=source, coupled=coupled)
        result = sample_points(
            path, _cell_points(self.XY, 2.0), ["UWND"], z_kind="native"
        )
        dx = 0.5 if source == "AWRF" else 0.0
        expected = [_bilinear(_stored(path, 2, "UWND"), x + dx, y) for x, y in self.XY]
        np.testing.assert_allclose(result["UWND"], expected, rtol=1e-5)

    def test_missing_map_factor_raises(self, tmp_path):
        path = tmp_path / "wrf.arl"
        write_coupled_wrf_file(path, map_factors=("MSFU", "MSFV"))
        with pytest.raises(ValueError, match="MSFT"):
            sample_points(path, _cell_points(self.XY, 2.0), ["WWND"], z_kind="native")

    def test_open_dataset_keeps_the_stored_values_and_says_how_to_convert(
        self, tmp_path
    ):
        path = tmp_path / "wrf.arl"
        write_coupled_wrf_file(path)
        ds = arlmet.open_dataset(path)
        np.testing.assert_array_equal(
            ds["UWND"].isel(time=0).sel(level=2).values, _stored(path, 2, "UWND")
        )
        assert "MSFU / MUU0" in ds["UWND"].attrs["description"]
        assert "MSFV / MUV0" in ds["VWND"].attrs["description"]
        assert "MSFT / 100" in ds["WWND"].attrs["description"]
        assert "TEMP" not in ds
        plain = tmp_path / "plain.arl"
        write_coupled_wrf_file(plain, coupled=False)
        assert "description" not in arlmet.open_dataset(plain)["UWND"].attrs


# --- pressure-level files over high ground, as NAM12's over the mountain West (prfprs) ---

# Levels 1 to 5 (hPa) and their HGTS (m MSL). With the ground at _SHGT = 1300 m and
# _PRSS = 850 hPa, 1000 and 950 hPa are below the ground, extrapolated by the model.
_PRS_LEVELS = [1000.0, 950.0, 900.0, 850.0, 800.0]
_PRS_HGTS = [100.0, 560.0, 1010.0, 1460.0, 1950.0]
_PRS_TEMP = [306.0, 302.0, 298.0, 290.0, 286.0]
_PRS_UWND = [-3.0, -2.5, -2.0, 4.0, 6.0]
_PRS_WWND = [0.0, 0.0, 0.0, 0.2, 0.3]
#: Height above ground of the first level above it (850 hPa).
_PRS_Z1 = _PRS_HGTS[3] - _SHGT


def write_pressure_column_file(path, *, t02m=True, u10m=True, shgt=_SHGT):
    """A pressure-level file: surface fields at level 0, HGTS/TEMP/UWND/WWND on 1-5."""
    grid = make_test_grid()
    axis = PressureAxis(levels=[0.0, *_PRS_LEVELS])

    def field(value):
        return np.full((grid.ny, grid.nx), value, dtype=np.float32)

    with File(path, mode="w", source="TEST", grid=grid, vertical_axis=axis) as arl:
        rs = arl.create_recordset(_COLUMN_TIME)
        rs.create_datarecord("SHGT", level=0, forecast=0, data=field(shgt))
        rs.create_datarecord("PRSS", level=0, forecast=0, data=field(_PRSS))
        if t02m:
            rs.create_datarecord("T02M", level=0, forecast=0, data=field(_T02M))
        if u10m:
            rs.create_datarecord("U10M", level=0, forecast=0, data=field(_U10M))
        for k in range(len(_PRS_LEVELS)):
            level = k + 1
            for name, values in (
                ("HGTS", _PRS_HGTS),
                ("TEMP", _PRS_TEMP),
                ("UWND", _PRS_UWND),
                ("WWND", _PRS_WWND),
            ):
                rs.create_datarecord(
                    name, level=level, forecast=0, data=field(values[k])
                )


class TestPressureColumnAsHysplit:
    """
    Pressure-level heights as HYSPLIT's prfprs finds them (#81).

    The profile starts at the ground (0 m AGL; T02M, U10M, PRSS) and skips the
    levels at or below it; between the ground and the first level above it,
    values are linear in height.
    """

    def test_below_the_first_level_values_come_from_the_ground(self, tmp_path):
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path)
        variables = ["TEMP", "UWND", "WWND", "HGTS", "pressure"]
        z = [10.0, 0.5 * _PRS_Z1]
        result = _sample_column(path, variables, z)
        frac = np.array(z) / _PRS_Z1
        np.testing.assert_allclose(
            result["TEMP"], _T02M + frac * (_PRS_TEMP[3] - _T02M), atol=1e-3
        )
        np.testing.assert_allclose(
            result["UWND"], _U10M + frac * (_PRS_UWND[3] - _U10M), atol=1e-4
        )
        np.testing.assert_allclose(result["WWND"], frac * _PRS_WWND[3], atol=1e-5)
        np.testing.assert_allclose(result["HGTS"], _SHGT + np.array(z), atol=1e-2)
        # PRSS and the first level above the ground are both 850 hPa here.
        np.testing.assert_allclose(result["pressure"], [_PRSS, _PRSS], rtol=1e-6)

    def test_pressure_is_interpolated_as_ln_p(self, tmp_path):
        # prfprs: ln p is linear in height between two levels (850 hPa at 160 m
        # AGL, 800 hPa at 650 m), so halfway it is the geometric mean, 824.62
        # hPa, not 825; at the levels it is the stored pressure.
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path)
        z4, z5 = _PRS_HGTS[3] - _SHGT, _PRS_HGTS[4] - _SHGT
        result = _sample_column(path, ["pressure"], [z4, 0.5 * (z4 + z5), z5])
        np.testing.assert_allclose(
            result["pressure"],
            [_PRS_LEVELS[3], np.sqrt(_PRS_LEVELS[3] * _PRS_LEVELS[4]), _PRS_LEVELS[4]],
            rtol=1e-6,
        )
        msl = _sample_column(path, ["pressure"], [0.5 * (z4 + z5) + _SHGT], "msl")
        np.testing.assert_allclose(
            msl["pressure"], [np.sqrt(_PRS_LEVELS[3] * _PRS_LEVELS[4])], rtol=1e-6
        )

    def test_levels_below_the_ground_are_not_used(self, tmp_path):
        # The 1000 and 950 hPa values (306 K, 302 K) never reach the profile.
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path)
        result = _sample_column(path, ["TEMP"], [0.0, 1.0, _PRS_Z1])
        assert result["TEMP"].max() <= _PRS_TEMP[3] + 1e-3
        np.testing.assert_allclose(result["TEMP"].iloc[[0, 2]], [_T02M, _PRS_TEMP[3]])

    def test_msl_starts_at_the_terrain(self, tmp_path):
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path)
        z = [_SHGT, _SHGT + 0.5 * _PRS_Z1, _PRS_HGTS[4]]
        result = _sample_column(path, ["TEMP"], z, z_kind="msl")
        np.testing.assert_allclose(
            result["TEMP"],
            [_T02M, 0.5 * (_T02M + _PRS_TEMP[3]), _PRS_TEMP[4]],
            atol=1e-3,
        )

    def test_without_surface_fields_the_ground_is_level_one(self, tmp_path):
        # PRFSFCT: T_ground = T(1) * (P(1) / PRSS) ** -0.286, with level 1 the file's
        # first level, here below the ground; U at the ground is U(1).
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path, t02m=False, u10m=False)
        result = _sample_column(path, ["TEMP", "UWND"], [0.0]).iloc[0]
        t_ground = _PRS_TEMP[0] * (_PRS_LEVELS[0] / _PRSS) ** -0.286
        np.testing.assert_allclose(result["TEMP"], t_ground, rtol=1e-6)
        np.testing.assert_allclose(result["UWND"], _PRS_UWND[0], atol=1e-4)

    def test_low_ground_below_every_level_is_not_nan(self, tmp_path):
        # The ground under the first level: a point between them used to be NaN.
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path, shgt=0.0)
        result = _sample_column(path, ["TEMP"], [0.5 * _PRS_HGTS[0]])
        np.testing.assert_allclose(
            result["TEMP"], [0.5 * (_T02M + _PRS_TEMP[0])], atol=1e-3
        )

    def test_pressure_targets_follow_the_column(self, tmp_path):
        # At pressures as at heights (#214): 975 hPa is under the ground (PRSS
        # 850 hPa), not the stored levels' 304 K; above the ground ln p from it.
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path)
        result = _sample_column(path, ["TEMP"], [975.0, 825.0], z_kind="pressure")
        frac = np.log(_PRSS / 825.0) / np.log(_PRSS / _PRS_LEVELS[4])
        expected = _T02M + frac * (_PRS_TEMP[4] - _T02M)
        np.testing.assert_allclose(result["TEMP"], [np.nan, expected], atol=1e-3)


@pytest.mark.parametrize("write", [write_column_file, write_pressure_column_file])
def test_below_the_ground_is_nan(tmp_path, write):
    path = tmp_path / "column.arl"
    write(path)
    result = _sample_column(path, ["TEMP", "pressure"], [-1.0]).iloc[0]
    assert np.isnan(result["TEMP"]) and np.isnan(result["pressure"])


def test_node_plan_builds_each_grid_point_once():
    """Points in one cell share its four grid points; a point off the grid has no weight (#261)."""
    from arlmet._ops.sample.horizontal import build_plan, node_plan

    # three in the first cell, one east of the grid
    lon = np.array([20.2, 20.7, 20.4, 50.0])
    lat = np.array([-9.8, -9.3, -9.5, -9.5])
    nodes, weights, cells = node_plan(
        build_plan(make_test_grid(), lon, lat, method="linear")
    )
    assert cells.shape == weights.shape == (4, 4)
    assert (cells[:, :3] == cells[:, :1]).all()
    corners = {(int(nodes.x0[c]), int(nodes.y0[c])) for c in cells[:, 0]}
    assert corners == {(0, 0), (1, 0), (0, 1), (1, 1)}
    assert nodes.inside[cells[:, 0]].all() and not nodes.inside[cells[:, 3]].any()
    assert (weights[:, 3] == 0.0).all()
    np.testing.assert_allclose(weights[:, :3].sum(axis=0), 1.0)


def test_pressure_at_native_levels_off_the_grid_is_nan(tmp_path):
    """A pressure-level file's pressure at native levels is NaN off the grid, as the fields are (#291)."""
    path = tmp_path / "met.arl"
    time = pd.Timestamp("2024-07-18 00:00")
    write_sampling_file(path, time=time)
    points = pd.DataFrame({"lon": [20.5, 80.0], "lat": [-9.5, -9.5], "z": [1.0, 1.0]})
    result = sample_points(
        path, points, ["TEMP", "pressure"], time=time, z_kind="native"
    )
    np.testing.assert_allclose(result["pressure"], [900.0, np.nan], rtol=1e-6)
    assert np.isnan(result["TEMP"].iloc[1])


def _write_pressure_file_with_zero_level(path, *, prss: bool = True):
    """The reproduction of #299: a pressure-level file that stores level 0 as 0 hPa, ground at 980 hPa."""
    fields = {
        (0, "SHGT"): 200.0,
        (1, "TEMP"): 290.0,
        (2, "TEMP"): 285.0,
        (3, "TEMP"): 280.0,
        (1, "HGTS"): 50.0,
        (2, "HGTS"): 900.0,
        (3, "HGTS"): 1900.0,
    }
    if prss:
        fields[(0, "PRSS")] = 980.0
    with File(
        path,
        mode="w",
        source="TEST",
        grid=make_test_grid(),
        vertical_axis=PressureAxis(levels=[0.0, 1000.0, 900.0, 800.0]),
    ) as arl:
        rs = arl.create_recordset("2024-07-18", forecast=0)
        for (level, name), value in fields.items():
            rs.create_datarecord(
                name,
                level,
                forecast=0,
                data=np.full((20, 20), value, np.float32),
            )


def test_pressure_at_native_level_0_of_a_pressure_file_is_the_surface_pressure(
    tmp_path,
):
    """Level 0 is the ground, at PRSS, not the 0 hPa the file stores, and z in [0, 1) starts from it (#299)."""
    path = tmp_path / "p.arl"
    _write_pressure_file_with_zero_level(path)
    points = pd.DataFrame(
        {"lon": [25.0] * 4, "lat": [-5.0] * 4, "z": [0.0, 0.5, 1.0, 1.5]}
    )
    result = sample_points(path, points, ["pressure", "PRSS"], z_kind="native")
    np.testing.assert_allclose(result["PRSS"], 980.0)
    # Level 0 is the ground; level 1 is the stored 1000 hPa (below it, as NCEP
    # extrapolates), then 900 hPa; between levels pressure is read in ln p, as
    # HYSPLIT's prfprs does: exp(frac * (ln p1 - ln p0) + ln p0) (#338).
    np.testing.assert_allclose(
        result["pressure"],
        [980.0, np.sqrt(980.0 * 1000.0), 1000.0, np.sqrt(1000.0 * 900.0)],
        rtol=1e-6,
    )


def test_pressure_at_native_levels_of_a_pressure_file_without_prss_raises(tmp_path):
    """Without PRSS level 0 has no pressure: the error names the missing field (#299)."""
    path = tmp_path / "p.arl"
    _write_pressure_file_with_zero_level(path, prss=False)
    points = pd.DataFrame({"lon": [25.0], "lat": [-5.0], "z": [1.5]})
    with pytest.raises(ValueError, match="PRSS"):
        sample_points(path, points, ["pressure"], z_kind="native")


class TestHorizontalInterpolation:
    """Verify bilinear weights and nearest-neighbor snapping."""

    def _write_gradient_file(self, path, time):
        """Single-level file; TEMP[y, x] = x + 10.0 * y. Single level avoids vertical interp."""
        grid = make_test_grid()
        vaxis = PressureAxis(levels=[0.0])
        yy, xx = np.meshgrid(np.arange(grid.ny), np.arange(grid.nx), indexing="ij")
        temp = (xx + 10.0 * yy).astype(np.float32)
        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
            rs = arl.create_recordset(time)
            rs.create_datarecord("TEMP", level=0, forecast=0, data=temp)
        return grid, temp

    def test_bilinear_weights_match_manual_calculation(self, tmp_path):
        path = tmp_path / "bilinear.arl"
        time = pd.Timestamp("2024-07-18")
        grid, temp = self._write_gradient_file(path, time)

        test_lon, test_lat = 20.5, -9.5
        x_frac, y_frac = grid.fractional_indices(
            np.array([test_lon]), np.array([test_lat])
        )
        x0 = int(np.floor(x_frac[0]))
        y0 = int(np.floor(y_frac[0]))
        wx = float(x_frac[0] - x0)
        wy = float(y_frac[0] - y0)
        expected = (
            (1 - wx) * (1 - wy) * float(temp[y0, x0])
            + wx * (1 - wy) * float(temp[y0, x0 + 1])
            + (1 - wx) * wy * float(temp[y0 + 1, x0])
            + wx * wy * float(temp[y0 + 1, x0 + 1])
        )

        points = pd.DataFrame({"lon": [test_lon], "lat": [test_lat], "z": [0.0]})
        with File(path) as arl:
            result = sample_points(arl, points, ["TEMP"], time=time, z_kind="native")

        np.testing.assert_allclose(result["TEMP"].iloc[0], expected, atol=1e-3)

    def test_nearest_snaps_to_closest_cell(self, tmp_path):
        path = tmp_path / "nearest.arl"
        time = pd.Timestamp("2024-07-18")
        grid, temp = self._write_gradient_file(path, time)

        test_lon, test_lat = 20.5, -9.5
        x_frac, y_frac = grid.fractional_indices(
            np.array([test_lon]), np.array([test_lat])
        )
        nx_idx = int(np.rint(float(x_frac[0])))
        ny_idx = int(np.rint(float(y_frac[0])))
        expected = float(temp[ny_idx, nx_idx])

        points = pd.DataFrame({"lon": [test_lon], "lat": [test_lat], "z": [0.0]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="native", method="nearest"
            )

        np.testing.assert_allclose(result["TEMP"].iloc[0], expected, atol=1e-3)

    def test_off_grid_point_returns_nan(self, tmp_path):
        path = tmp_path / "offgrid.arl"
        time = pd.Timestamp("2024-07-18")
        self._write_gradient_file(path, time)

        # lon=0.0 is far outside the test grid (sync_lon=20)
        points = pd.DataFrame({"lon": [0.0], "lat": [-10.0], "z": [0.0]})
        with File(path) as arl:
            result = sample_points(arl, points, ["TEMP"], time=time, z_kind="native")

        assert np.isnan(result["TEMP"].iloc[0])


# --- between grid points: each grid point's column first, then the blend (#116) ---


@writes_small_uniform_fields
def write_hilly_file(path, *, flag=1, source="TEST", grid=None, levels=None):
    """
    A sigma (flag 1) or pressure-level (flag 2) file whose columns differ from cell to cell.

    Terrain, surface pressure and every level's pressure (sigma) or height
    (pressure levels), temperature and winds vary at random between grid
    points, so the levels' heights and pressures differ between neighbors.
    """
    grid = grid if grid is not None else make_test_grid()
    rng = np.random.default_rng(116)

    def noise(scale=1.0):
        return scale * rng.random((grid.ny, grid.nx))

    def f32(values):
        return np.asarray(values, dtype=np.float32)

    if flag == 1:
        axis = SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9, 0.8])
        shgt = 1300.0 + noise(600.0)
        prss = 870.0 - 0.1 * (shgt - 1300.0) + noise(3.0)
    else:
        axis = PressureAxis(levels=levels or [0.0, 1000.0, 925.0, 850.0, 700.0, 500.0])
        shgt = 300.0 + noise(900.0)
        prss = 1013.25 * np.exp(-shgt / 8000.0)
    t02m = 285.0 + noise(4.0)
    with File(path, mode="w", source=source, grid=grid, vertical_axis=axis) as arl:
        rs = arl.create_recordset(_COLUMN_TIME)
        for name, values in (
            ("SHGT", shgt),
            ("PRSS", prss),
            ("T02M", t02m),
            ("U10M", 2.0 + noise(2.0)),
            ("V10M", -1.0 + noise(2.0)),
        ):
            rs.create_datarecord(name, level=0, forecast=0, data=f32(values))
        for level in range(1, len(axis.levels)):
            if flag == 1:
                pres = prss * axis.levels[level] - noise(8.0)
                rs.create_datarecord("PRES", level=level, forecast=0, data=f32(pres))
            else:
                hgts = 8000.0 * np.log(1013.25 / axis.levels[level]) + noise(40.0)
                rs.create_datarecord("HGTS", level=level, forecast=0, data=f32(hgts))
            temp = t02m - 2.0 - 3.0 * level + noise(2.0)
            rs.create_datarecord("TEMP", level=level, forecast=0, data=f32(temp))
            sphu = np.full_like(shgt, 0.008 - 0.001 * level)
            rs.create_datarecord("SPHU", level=level, forecast=0, data=f32(sphu))
            uwnd = 4.0 + 3.0 * level + noise(3.0)
            rs.create_datarecord("UWND", level=level, forecast=0, data=f32(uwnd))
            vwnd = -2.0 + level + noise(2.0)
            rs.create_datarecord("VWND", level=level, forecast=0, data=f32(vwnd))


def test_each_field_is_read_once_per_time_step(tmp_path, monkeypatch):
    """TEMP and SPHU feed the column and the profiles but are read once each (#264)."""
    from arlmet._ops.sample import fields

    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    reads = []
    read_field = fields._read_field

    def counting(recordset, variable, level, window):
        reads.append((variable, level))
        return read_field(recordset, variable, level, window)

    monkeypatch.setattr(fields, "_read_field", counting)
    points = pd.DataFrame({"lon": [21.3], "lat": [-8.6], "z": [20000.0]})
    sample_points(path, points, ["TEMP", "pressure"], time=_COLUMN_TIME, z_kind="agl")
    assert len(reads) == len(set(reads))
    assert ("TEMP", 1) in reads and ("SPHU", 1) in reads


class TestBetweenGridPointsAsHysplit:
    """
    Between grid points, each grid point's column is interpolated first (#116).

    HYSPLIT's ``prfcom`` builds the profile at every grid point and ``adv3nt``
    blends the four around a point at the point's height. Where the levels'
    heights or pressures differ between grid points, that differs from
    blending each level first and interpolating the blended column. By hand
    here: sample each of the four grid points, then blend them bilinearly.
    """

    # Array positions between grid points of the fixture grid.
    XY = [(4.3, 7.6), (10.75, 2.2), (15.5, 15.5)]
    VARIABLES = ["TEMP", "UWND", "VWND", "PRES", "SPHU", "pressure"]
    HEIGHTS = [5.0, 40.0, 150.0, 400.0, 900.0]

    @staticmethod
    def _by_hand(path, variables, z, z_kind, *, stagger=(0.0, 0.0), xy=XY):
        """At each position of *xy*: the four grid points around it, sampled at *z*, blended."""
        out = {name: [] for name in variables}
        for x, y in xy:
            # A staggered wind's grid point (i, j) is read at mass position (i - dx, j - dy).
            xs, ys = x + stagger[0], y + stagger[1]
            i, j = int(np.floor(xs)), int(np.floor(ys))
            wx, wy = xs - i, ys - j
            nodes = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
            weights = [(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy]
            at = [(a - stagger[0], b - stagger[1]) for a, b in nodes]
            values = sample_points(
                path, _cell_points(at, z), variables, z_kind=z_kind, file_levels=True
            )
            for name in variables:
                # a grid point with no value at z does not count; the rest are reweighted
                has = [
                    (w, v)
                    for w, v in zip(weights, values[name], strict=True)
                    if np.isfinite(v)
                ]
                total = sum(w for w, _ in has)
                out[name].append(
                    sum(w * v for w, v in has) / total if total else np.nan
                )
        return pd.DataFrame(out)

    def _check(self, path, variables, targets, z_kind, *, stagger=(0.0, 0.0)):
        for z in targets:
            result = sample_points(
                path,
                _cell_points(self.XY, z),
                variables,
                z_kind=z_kind,
                file_levels=True,
            )
            expected = self._by_hand(path, variables, z, z_kind, stagger=stagger)
            for name in variables:
                np.testing.assert_allclose(
                    result[name], expected[name], rtol=1e-6, atol=1e-5, err_msg=name
                )

    def test_sigma_heights(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        self._check(path, self.VARIABLES, self.HEIGHTS, "agl")

    @staticmethod
    def _each_level_first(path, variables, target, xy):
        """
        Blend each level first by hand, then read the blended column at *target*.

        Native levels are at one coordinate at every grid point, so sampling them
        blends each level; the column is read in ln p (#214), and PRES as ln p.
        """
        levels = [
            sample_points(
                path,
                _cell_points(xy, float(k)),
                [*variables, "pressure"],
                z_kind="native",
            )
            for k in range(5)
        ]
        ln_p = np.log(np.stack([lv["pressure"] for lv in levels], axis=1)[:, ::-1])
        ln_target = np.log(target)
        out = {}
        for name in variables:
            v = np.stack([lv[name] for lv in levels], axis=1)[:, ::-1]
            out[name] = [
                np.exp(np.interp(ln_target, pp, np.log(vv), left=np.nan, right=np.nan))
                if name == "PRES"
                else np.interp(ln_target, pp, vv, left=np.nan, right=np.nan)
                for pp, vv in zip(ln_p, v, strict=True)
            ]
        return pd.DataFrame(out)

    def test_sigma_pressures_blend_each_level_first(self, tmp_path):
        # HYSPLIT has no pressure targets: there each level is blended first, as before.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        variables = ["TEMP", "UWND", "PRES"]
        for target in [850.0, 820.0, 780.0, 720.0]:
            result = sample_points(
                path, _cell_points(self.XY, target), variables, z_kind="pressure"
            )
            expected = self._each_level_first(path, variables, target, self.XY)
            for name in variables:
                np.testing.assert_allclose(
                    result[name], expected[name], rtol=1e-6, atol=1e-4, err_msg=name
                )

    def test_pressure_above_the_ground_at_the_point_has_a_value(self, tmp_path):
        # A target just above the ground at the point, though one of the grid
        # points around it has its ground above the target: read near the ground
        # of the point's own (blended) column.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        with File(path) as met:
            prss = met[_COLUMN_TIME][(0, "PRSS")].read().astype(float)
        corners = np.stack([prss[:-1, :-1], prss[:-1, 1:], prss[1:, :-1], prss[1:, 1:]])
        center = corners.mean(axis=0)
        j, i = np.argwhere(corners.min(axis=0) < center - 5.0)[0]
        target = float(center[j, i]) - 2.0
        xy = [(i + 0.5, j + 0.5)]
        variables = ["TEMP", "UWND", "PRES"]
        result = sample_points(
            path, _cell_points(xy, target), variables, z_kind="pressure"
        )
        expected = self._each_level_first(path, variables, target, xy)
        assert np.isfinite(result[variables].to_numpy()).all()
        for name in variables:
            np.testing.assert_allclose(
                result[name], expected[name], rtol=1e-6, atol=1e-4, err_msg=name
            )

    def test_height_below_the_top_at_some_grid_points_has_a_value(self, tmp_path):
        # Near the top, a neighbor whose column ends below the height does not count.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path, flag=2)
        with File(path) as met:
            rs = met[_COLUMN_TIME]
            top = (rs[(5, "HGTS")].read() - rs[(0, "SHGT")].read()).astype(float)
        corners = np.stack([top[:-1, :-1], top[:-1, 1:], top[1:, :-1], top[1:, 1:]])
        spread = corners.max(axis=0) - corners.min(axis=0)
        j, i = np.unravel_index(np.argmax(spread), spread.shape)
        z = float(corners[:, j, i].min()) + 0.25 * float(spread[j, i])
        xy = [(i + 0.5, j + 0.5)]
        result = sample_points(
            path, _cell_points(xy, z), ["TEMP", "UWND"], z_kind="agl", file_levels=True
        )
        expected = self._by_hand(path, ["TEMP", "UWND"], z, "agl", xy=xy)
        assert np.isfinite(result[["TEMP", "UWND"]].to_numpy()).all()
        for name in ["TEMP", "UWND"]:
            np.testing.assert_allclose(
                result[name], expected[name], rtol=1e-6, atol=1e-5, err_msg=name
            )

    def test_a_grid_point_given_by_its_lon_lat_is_its_own_column(self, tmp_path):
        # On a projected grid the round trip leaves weights of about 1e-12 toward
        # the neighbors: those do not count, even just above the grid point's own
        # top, where a neighbor's column still has a value.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path, flag=2, grid=make_lambert_grid(20, 20))
        with File(path) as met:
            coords = met.grid.calculate_coords()
            rs = met[_COLUMN_TIME]
            top = (rs[(5, "HGTS")].read() - rs[(0, "SHGT")].read()).astype(float)
        lon, lat = coords["lon"][1], coords["lat"][1]
        higher_east = top[1:-1, 2:] - top[1:-1, 1:-1] > 60.0
        cells = [(i + 1, j + 1) for j, i in np.argwhere(higher_east)[:4]]
        variables = ["TEMP", "UWND"]
        for dz in (-30.0, 20.0):  # below, then above the grid point's own top
            points = pd.DataFrame(
                {
                    "lon": [lon[j, i] for i, j in cells],
                    "lat": [lat[j, i] for i, j in cells],
                    "z": [top[j, i] + dz for i, j in cells],
                }
            )
            linear = sample_points(
                path, points, variables, z_kind="agl", file_levels=True
            )
            nearest = sample_points(
                path,
                points,
                variables,
                z_kind="agl",
                method="nearest",
                file_levels=True,
            )
            np.testing.assert_allclose(linear[variables], nearest[variables], rtol=1e-5)
        assert np.isnan(linear[variables].to_numpy()).all()

    def test_pressure_levels_at_heights(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path, flag=2)
        variables = ["TEMP", "UWND", "VWND", "SPHU", "pressure"]
        self._check(path, variables, [5.0, 150.0, 900.0, 2500.0], "agl")

    def test_msl_is_above_the_ground_at_the_point(self, tmp_path):
        # Each grid point's column is read at the point's height above its own
        # ground: the height above sea level less the terrain at the point.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        terrain = sample_points(
            path, _cell_points(self.XY, 0.0), ["SHGT"], z_kind="pressure"
        )["SHGT"]
        for z_agl in self.HEIGHTS:
            z_msl = (terrain + z_agl).to_numpy()
            result = sample_points(
                path,
                _cell_points(self.XY, z_msl),
                self.VARIABLES,
                z_kind="msl",
                file_levels=True,
            )
            expected = self._by_hand(path, self.VARIABLES, z_agl, "agl")
            for name in self.VARIABLES:
                np.testing.assert_allclose(
                    result[name], expected[name], rtol=1e-6, atol=1e-4, err_msg=name
                )

    def test_wrf_winds_blend_their_own_grid_points(self, tmp_path):
        # On an AWRF file UWND is read half a cell east: from the columns of the
        # four U points around that position.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path, source="AWRF")
        self._check(path, ["UWND"], self.HEIGHTS, "agl", stagger=(0.5, 0.0))
        self._check(path, ["VWND"], self.HEIGHTS, "agl", stagger=(0.0, 0.5))

    def test_a_grid_point_with_no_weight_does_not_count(self, tmp_path):
        # On a grid point, at a height above its east neighbor's top level (NaN
        # there), the value is still the grid point's own.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path, flag=2)
        with File(path) as met:
            rs = met[_COLUMN_TIME]
            top = rs[(5, "HGTS")].read() - rs[(0, "SHGT")].read()
        j, i = np.argwhere(top[:, :-1] - top[:, 1:] > 50.0)[0]
        z = 0.5 * (top[j, i] + top[j, i + 1])
        points = _cell_points([(float(i), float(j))], z)
        linear = sample_points(path, points, ["TEMP"], z_kind="agl", file_levels=True)
        nearest = sample_points(
            path, points, ["TEMP"], z_kind="agl", method="nearest", file_levels=True
        )
        east = sample_points(
            path,
            _cell_points([(i + 1.0, float(j))], z),
            ["TEMP"],
            z_kind="agl",
            file_levels=True,
        )
        assert np.isnan(east["TEMP"]).all()
        assert np.isfinite(linear["TEMP"]).all()
        pd.testing.assert_frame_equal(linear, nearest)


class TestSamplingErrors:
    """Correct NaN and error behavior for out-of-range targets and missing fields."""

    def test_z_above_all_levels_native_returns_nan(self, tmp_path):
        path = tmp_path / "range.arl"
        time = pd.Timestamp("2024-07-18")
        write_sampling_file(path, time=time)

        # native level indices are [0, 1, 2]; z=100 is well above the highest
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [100.0]})
        with File(path) as arl:
            result = sample_points(arl, points, ["TEMP"], time=time, z_kind="native")

        assert np.isnan(result["TEMP"].iloc[0])

    def test_z_below_lowest_agl_returns_nan(self, tmp_path):
        path = tmp_path / "range.arl"
        time = pd.Timestamp("2024-07-18")
        write_sampling_file_with_hgts(path, time=time)  # AGL = [0, 1000, 2000] m

        # -100 m AGL is below the lowest level
        points = pd.DataFrame({"lon": [20.0], "lat": [-10.0], "z": [-100.0]})
        with File(path) as arl:
            result = sample_points(
                arl, points, ["TEMP"], time=time, z_kind="agl", file_levels=True
            )

        assert np.isnan(result["TEMP"].iloc[0])

    def test_duplicate_time_across_files_raises(self, tmp_path):
        path = tmp_path / "dup.arl"
        time = pd.Timestamp("2024-07-18")
        write_sampling_file(path, time=time)

        points = pd.DataFrame(
            {"lon": [20.0], "lat": [-10.0], "z": [950.0], "time": [time]}
        )
        with File(path) as f, pytest.raises(ValueError, match="Multiple input files"):
            sample_points([f, f], points, ["TEMP"], z_kind="pressure")


class TestMultiTimeFile:
    """Sampling a single file that contains multiple recordsets."""

    def test_dispatches_by_time_column(self, tmp_path):
        path = tmp_path / "multi.arl"
        time0 = pd.Timestamp("2024-07-18 00:00")
        time1 = pd.Timestamp("2024-07-18 06:00")

        grid = make_test_grid()
        vaxis = PressureAxis(levels=[0.0, 900.0, 800.0])

        with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
            for t, base in [(time0, 280.0), (time1, 300.0)]:
                rs = arl.create_recordset(t)
                prss = np.full((grid.ny, grid.nx), 1000.0, dtype=np.float32)
                rs.create_datarecord("PRSS", level=0, forecast=0, data=prss)
                for i, val in enumerate([base, base + 10.0, base + 20.0]):
                    data = np.full((grid.ny, grid.nx), val, dtype=np.float32)
                    rs.create_datarecord("TEMP", level=i, forecast=0, data=data)

        # 950 hPa between the ground (PRSS 1000 hPa) and 900 hPa, in ln p (#214):
        # time0 280 K + 10 K * 0.487, time1 20 K more
        points = pd.DataFrame(
            {
                "time": [time0, time1],
                "lon": [20.0, 20.0],
                "lat": [-10.0, -10.0],
                "z": [950.0, 950.0],
            }
        )
        with File(path) as arl:
            result = sample_points(arl, points, ["TEMP"], z_kind="pressure")

        t950 = 280.0 + 10.0 * np.log(1000.0 / 950.0) / np.log(1000.0 / 900.0)
        np.testing.assert_allclose(
            result["TEMP"].to_numpy(), [t950, t950 + 20.0], atol=1e-3
        )


# --- result shape, time resolution, and argument validation ---

TIME0 = pd.Timestamp("2024-07-18 00:00")
TIME1 = pd.Timestamp("2024-07-18 06:00")


#: TEMP at 950 hPa in write_two_time_file at TIME0 (TIME1 is 20 K more): the
#: ground at PRSS 1000 hPa, 280 K, read in ln p up to 900 hPa, 290 K (#214).
T950_TWO = 280.0 + 10.0 * np.log(1000.0 / 950.0) / np.log(1000.0 / 900.0)


def write_two_time_file(path):
    """Write uniform TEMP that samples to T950_TWO (TIME0) and 20 K more (TIME1) at 950 hPa."""
    grid = make_test_grid()
    vaxis = PressureAxis(levels=[0.0, 900.0, 800.0])
    prss = np.full((grid.ny, grid.nx), 1000.0, dtype=np.float32)
    with File(path, mode="w", source="TEST", grid=grid, vertical_axis=vaxis) as arl:
        for t, base in [(TIME0, 280.0), (TIME1, 300.0)]:
            rs = arl.create_recordset(t)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=prss)
            for i, val in enumerate([base, base + 10.0, base + 20.0]):
                data = np.full((grid.ny, grid.nx), val, dtype=np.float32)
                rs.create_datarecord("TEMP", level=i, forecast=0, data=data)
    return path


class TestSampleResult:
    def test_preserves_caller_columns_and_index(self, tmp_path):
        path = write_two_time_file(tmp_path / "multi.arl")
        points = pd.DataFrame(
            {
                "site": ["a", "b", "c"],
                "time": [TIME1, TIME0, TIME1],
                "lon": [20, 20, 20],  # ints stay ints: the result is a copy
                "lat": [-10.0, -10.0, -10.0],
                "z": [950.0, 950.0, 950.0],
                "obs": [1.0, 2.0, 3.0],
            },
            index=pd.Index([7, 3, 7], name="id"),  # non-default, duplicated
        )

        result = sample_points(path, points, ["TEMP"], z_kind="pressure")

        assert list(result.columns) == [*points.columns, "TEMP"]
        pd.testing.assert_index_equal(result.index, points.index)
        pd.testing.assert_frame_equal(result[points.columns], points)
        np.testing.assert_allclose(
            result["TEMP"], [T950_TWO + 20.0, T950_TWO, T950_TWO + 20.0], atol=1e-3
        )
        assert "TEMP" not in points.columns  # input is not modified

    def test_multi_file_preserves_columns_and_order(self, tmp_path):
        f0, f1 = tmp_path / "t0.arl", tmp_path / "t1.arl"
        write_sampling_file(f0, time=TIME0, temp_offset=0.0)
        write_sampling_file(f1, time=TIME1, temp_offset=10.0)
        points = pd.DataFrame(
            {
                "time": [TIME1, TIME0, TIME1],
                "lon": [20.0, 20.0, 20.0],
                "lat": [-10.0, -10.0, -10.0],
                "z": [1000.0, 1000.0, 1000.0],
                "tag": ["x", "y", "z"],
            },
            index=["p", "q", "r"],
        )

        result = sample_points([f0, f1], points, ["TEMP"], z_kind="pressure")

        assert list(result.index) == ["p", "q", "r"]
        assert list(result["tag"]) == ["x", "y", "z"]
        np.testing.assert_allclose(result["TEMP"], [290.0, 280.0, 290.0], atol=0.1)

    def test_accepts_mapping_points(self, tmp_path):
        path = tmp_path / "met.arl"
        write_sampling_file(path, time=TIME0)
        points = {"lon": [20.0], "lat": [-10.0], "z": [1000.0], "note": ["n"]}

        result = sample_points(path, points, "TEMP", z_kind="pressure")

        assert list(result.columns) == ["lon", "lat", "z", "note", "TEMP"]

    def test_variable_colliding_with_column_raises(self, tmp_path):
        path = tmp_path / "met.arl"
        write_sampling_file(path, time=TIME0)
        points = pd.DataFrame(
            {"lon": [20.0], "lat": [-10.0], "z": [1000.0], "TEMP": [1.0]}
        )

        with pytest.raises(ValueError, match="collide with existing columns"):
            sample_points(path, points, ["TEMP"], z_kind="pressure")


class TestSampleTimeResolution:
    POINTS = {"lon": [20.0], "lat": [-10.0], "z": [950.0]}

    def test_time_column_and_time_argument_is_ambiguous(self, tmp_path):
        path = write_two_time_file(tmp_path / "multi.arl")
        points = pd.DataFrame({**self.POINTS, "time": [TIME0]})

        with pytest.raises(ValueError, match="pass only one"):
            sample_points(path, points, ["TEMP"], time=TIME0, z_kind="pressure")
        with File(path) as arl, pytest.raises(ValueError, match="pass only one"):
            sample_points(arl, points, ["TEMP"], time=TIME0, z_kind="pressure")

    def test_time_argument_applies_to_every_point(self, tmp_path):
        path = write_two_time_file(tmp_path / "multi.arl")

        result = sample_points(
            path, self.POINTS, ["TEMP"], time="2024-07-18 06:00", z_kind="pressure"
        )

        np.testing.assert_allclose(result["TEMP"], [T950_TWO + 20.0], atol=1e-3)
        assert "time" not in result.columns

    def test_time_argument_dispatches_across_files(self, tmp_path):
        f0, f1 = tmp_path / "t0.arl", tmp_path / "t1.arl"
        write_sampling_file(f0, time=TIME0, temp_offset=0.0)
        write_sampling_file(f1, time=TIME1, temp_offset=10.0)
        points = {"lon": [20.0], "lat": [-10.0], "z": [1000.0]}

        result = sample_points(
            [f0, f1], points, ["TEMP"], time=TIME1, z_kind="pressure"
        )

        np.testing.assert_allclose(result["TEMP"], [290.0], atol=0.1)

    def test_single_time_input_is_implied(self, tmp_path):
        path = tmp_path / "met.arl"
        write_sampling_file(path, time=TIME0)
        points = {"lon": [20.0], "lat": [-10.0], "z": [1000.0]}

        result = sample_points(path, points, ["TEMP"], z_kind="pressure")

        np.testing.assert_allclose(result["TEMP"], [280.0], atol=0.1)

    def test_no_time_for_multi_time_input_raises(self, tmp_path):
        path = write_two_time_file(tmp_path / "multi.arl")

        with pytest.raises(ValueError, match="needs a time"):
            sample_points(path, self.POINTS, ["TEMP"], z_kind="pressure")

    def test_missing_time_raises_same_error_for_one_or_many_files(self, tmp_path):
        f0, f1 = tmp_path / "t0.arl", tmp_path / "t1.arl"
        write_sampling_file(f0, time=TIME0)
        write_sampling_file(f1, time=TIME1)
        points = pd.DataFrame({**self.POINTS, "time": [pd.Timestamp("2030-01-01")]})

        match = (
            "No input file contains the requested point times: 2030-01-01.*"
            "does not interpolate in time.*hold 2024-07-18 00:00:00"
        )
        with pytest.raises(ValueError, match=match):
            sample_points(f0, points, ["TEMP"], z_kind="pressure")
        with File(f0) as arl, pytest.raises(ValueError, match=match):
            sample_points(arl, points, ["TEMP"], z_kind="pressure")
        with pytest.raises(ValueError, match=match):
            sample_points([f0, f1], points, ["TEMP"], z_kind="pressure")

    def test_time_between_steps_says_time_is_not_interpolated(self, tmp_path):
        path = write_two_time_file(tmp_path / "multi.arl")
        points = pd.DataFrame({**self.POINTS, "time": [TIME0 + pd.Timedelta(hours=1)]})

        with pytest.raises(
            ValueError, match=r"does not interpolate in time.*every 6 hours"
        ):
            sample_points(path, points, ["TEMP"], z_kind="pressure")

    def test_nat_time_raises(self, tmp_path):
        path = write_two_time_file(tmp_path / "multi.arl")
        points = pd.DataFrame({**self.POINTS, "time": [pd.NaT]})

        with pytest.raises(ValueError, match="NaT"):
            sample_points(path, points, ["TEMP"], z_kind="pressure")


class TestSampleArguments:
    POINTS = {"lon": [20.0], "lat": [-10.0], "z": [950.0]}

    def test_invalid_z_kind_and_method_raise(self, tmp_path):
        path = tmp_path / "met.arl"
        write_sampling_file(path, time=TIME0)

        with pytest.raises(ValueError, match="z_kind"):
            sample_points(path, self.POINTS, ["TEMP"], z_kind="height")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="method"):
            sample_points(
                path, self.POINTS, ["TEMP"], method="cubic", z_kind="pressure"
            )  # type: ignore[arg-type]
        with File(path) as arl, pytest.raises(ValueError, match="z_kind"):
            sample_points(arl, self.POINTS, ["TEMP"], z_kind="height")  # type: ignore[arg-type]

    def test_files_keyword_and_keyword_only_options(self, tmp_path):
        path = tmp_path / "met.arl"
        write_sampling_file(path, time=TIME0)

        result = sample_points(
            files=path, points=self.POINTS, variables=["TEMP"], z_kind="pressure"
        )
        assert "TEMP" in result.columns
        with pytest.raises(TypeError):
            sample_points(path, self.POINTS, ["TEMP"], TIME0, z_kind="pressure")  # type: ignore[misc]
        with pytest.raises(TypeError, match="z_kind"):
            sample_points(path, self.POINTS, ["TEMP"])  # type: ignore[call-arg]

    def test_empty_file_sequence_raises(self):
        with pytest.raises(ValueError, match="at least one input file"):
            sample_points([], self.POINTS, ["TEMP"], z_kind="pressure")


# --- earth-relative winds on projected grids ---


def make_lambert_grid(nx: int = 30, ny: int = 30) -> Grid:
    """HRRR-like Lambert conformal grid over the western US."""
    projection = Projection(
        pole_lat=90.0,
        pole_lon=0.0,
        tangent_lat=38.5,
        tangent_lon=-97.5,
        grid_size=30.0,
        orientation=0.0,
        cone_angle=38.5,
        sync_x=1.0,
        sync_y=1.0,
        sync_lat=36.0,
        sync_lon=-118.0,
    )
    return Grid(projection=projection, nx=nx, ny=ny)


def write_wind_file(path, grid: Grid, *, time: pd.Timestamp, u: float, v: float):
    """Single-level file with uniform grid-relative winds on *grid*."""
    vertical_axis = PressureAxis(levels=[0.0, 850.0])  # level 0 holds surface fields
    shape = (grid.ny, grid.nx)
    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        rs = arl.create_recordset(time)
        for name, value in (("UWND", u), ("VWND", v), ("U10M", u), ("V10M", v)):
            rs.create_datarecord(
                name,
                level=1 if name in {"UWND", "VWND"} else 0,
                forecast=0,
                data=np.full(shape, value, dtype=np.float32),
            )


def _lambert_points(grid: Grid) -> pd.DataFrame:
    coords = grid.calculate_coords()
    lons = coords["lon"][1]  # coords are (dims, array) pairs
    lats = coords["lat"][1]
    rows = [(5, 5), (10, 20), (25, 12)]
    return pd.DataFrame(
        {
            "lon": [float(lons[j, i]) for j, i in rows],
            "lat": [float(lats[j, i]) for j, i in rows],
            "z": [850.0] * len(rows),
        }
    )


def test_sample_points_earth_relative_rotates_lambert_winds(tmp_path):
    grid = make_lambert_grid()
    time = pd.Timestamp("2024-07-01T00:00")
    path = tmp_path / "lcc.arl"
    write_wind_file(path, grid, time=time, u=3.0, v=4.0)
    points = _lambert_points(grid)

    stored = sample_points(path, points, ["UWND", "VWND"], z_kind="pressure")
    rotated = sample_points(
        path, points, ["UWND", "VWND"], earth_relative=True, z_kind="pressure"
    )

    np.testing.assert_allclose(stored["UWND"], 3.0, rtol=1e-5)
    np.testing.assert_allclose(stored["VWND"], 4.0, rtol=1e-5)

    # HRRR's documented rotation: angle = sin(lat_1) * (lon - lon_0)
    angle = np.radians(np.sin(np.radians(38.5)) * (points["lon"].to_numpy() + 97.5))
    expected_u = np.cos(angle) * 3.0 + np.sin(angle) * 4.0
    expected_v = -np.sin(angle) * 3.0 + np.cos(angle) * 4.0
    np.testing.assert_allclose(rotated["UWND"], expected_u, rtol=1e-5)
    np.testing.assert_allclose(rotated["VWND"], expected_v, rtol=1e-5)
    # Rotation preserves speed.
    np.testing.assert_allclose(
        np.hypot(rotated["UWND"], rotated["VWND"]), 5.0, rtol=1e-5
    )
    # The rotation is not a no-op away from the central meridian.
    assert np.all(np.abs(rotated["UWND"] - 3.0) > 0.1)


def test_sample_points_earth_relative_rotates_10m_winds(tmp_path):
    grid = make_lambert_grid()
    time = pd.Timestamp("2024-07-01T00:00")
    path = tmp_path / "lcc.arl"
    write_wind_file(path, grid, time=time, u=3.0, v=4.0)
    points = _lambert_points(grid)

    upper = sample_points(
        path, points, ["UWND", "VWND"], earth_relative=True, z_kind="pressure"
    )
    surface = sample_points(
        path, points, ["U10M", "V10M"], earth_relative=True, z_kind="pressure"
    )
    np.testing.assert_allclose(surface["U10M"], upper["UWND"], rtol=1e-6)
    np.testing.assert_allclose(surface["V10M"], upper["VWND"], rtol=1e-6)


def test_sample_points_earth_relative_requires_both_components(tmp_path):
    grid = make_lambert_grid()
    time = pd.Timestamp("2024-07-01T00:00")
    path = tmp_path / "lcc.arl"
    write_wind_file(path, grid, time=time, u=3.0, v=4.0)
    points = _lambert_points(grid)

    with pytest.raises(ValueError, match="'UWND' was requested without 'VWND'"):
        sample_points(path, points, ["UWND"], earth_relative=True, z_kind="pressure")
    # Without the flag a lone component is fine.
    assert "UWND" in sample_points(path, points, ["UWND"], z_kind="pressure").columns


def test_sample_points_earth_relative_no_op_on_latlon(tmp_path):
    grid = make_test_grid()
    time = pd.Timestamp("2024-07-01T00:00")
    path = tmp_path / "latlon.arl"
    write_wind_file(path, grid, time=time, u=3.0, v=4.0)
    coords = grid.calculate_coords()
    points = pd.DataFrame(
        {
            "lon": coords["lon"][1][[2, 7]],
            "lat": coords["lat"][1][[3, 9]],
            "z": [850.0, 850.0],
        }
    )

    rotated = sample_points(
        path, points, ["UWND", "VWND"], earth_relative=True, z_kind="pressure"
    )
    np.testing.assert_allclose(rotated["UWND"], 3.0, rtol=1e-6)
    np.testing.assert_allclose(rotated["VWND"], 4.0, rtol=1e-6)


def write_global_file(path, time):
    """Write a 10-degree global lat/lon file whose TEMP equals the column longitude."""
    projection = Projection(
        pole_lat=90.0,
        pole_lon=0.0,
        tangent_lat=10.0,
        tangent_lon=10.0,
        grid_size=0.0,
        orientation=0.0,
        cone_angle=0.0,
        sync_x=1.0,
        sync_y=1.0,
        sync_lat=-90.0,
        sync_lon=0.0,
    )
    grid = Grid(projection=projection, nx=36, ny=19)
    lons = np.arange(36, dtype=np.float32) * 10.0  # 0, 10, ..., 350
    field = np.broadcast_to(lons, (19, 36)).copy()
    with File(
        path,
        mode="w",
        source="TEST",
        grid=grid,
        vertical_axis=PressureAxis(levels=[0.0, 1000.0]),
    ) as arl:
        rs = arl.create_recordset(time, forecast=0)
        rs.create_datarecord("TEMP", level=1, forecast=0, data=field)
    return path


def test_sample_points_global_grid_western_hemisphere(tmp_path):
    time = pd.Timestamp("2024-01-01 00:00")
    path = write_global_file(tmp_path / "global.arl", time)
    # -90 and 270 are the same meridian; both used to fall off a 0-360 grid.
    points = pd.DataFrame(
        {
            "lon": [-90.0, 270.0, 45.0, -175.0],
            "lat": [30.0, 30.0, 30.0, 30.0],
            "z": [1.0, 1.0, 1.0, 1.0],
            "time": [time] * 4,
        }
    )

    result = sample_points(path, points, ["TEMP"], z_kind="native")

    np.testing.assert_allclose(result["TEMP"], [270.0, 270.0, 45.0, 185.0])


def test_sample_points_global_grid_interpolates_across_seam(tmp_path):
    time = pd.Timestamp("2024-01-01 00:00")
    path = write_global_file(tmp_path / "global.arl", time)
    # 355 E lies between the last column (350) and the first (0 == 360).
    points = pd.DataFrame(
        {"lon": [355.0, -5.0], "lat": [0.0, 0.0], "z": [1.0, 1.0], "time": [time] * 2}
    )

    linear = sample_points(path, points, ["TEMP"], z_kind="native")
    nearest = sample_points(path, points, ["TEMP"], z_kind="native", method="nearest")

    # Halfway between TEMP=350 (x=35) and TEMP=0 (x=0, wrapped).
    np.testing.assert_allclose(linear["TEMP"], [175.0, 175.0])
    assert set(nearest["TEMP"]) <= {350.0, 0.0}


def test_sample_points_regional_latlon_grid_still_masks_outside(tmp_path):
    time = pd.Timestamp("2024-01-01 00:00")
    path = tmp_path / "regional.arl"
    write_sampling_file(path, time=time)
    # make_test_grid spans lon 20-39: 10 E (west of it) and 200 E are outside.
    points = pd.DataFrame(
        {"lon": [10.0, 200.0], "lat": [0.0, 0.0], "z": [1.0, 1.0], "time": [time] * 2}
    )

    result = sample_points(path, points, ["TEMP"], z_kind="native")

    assert result["TEMP"].isna().all()


def test_sample_points_global_grid_just_west_of_the_first_column(tmp_path):
    """A longitude a rounding error west of 0 E is column 0, not off the grid (#134)."""
    time = pd.Timestamp("2024-01-01 00:00")
    path = write_global_file(tmp_path / "global.arl", time)
    # (-1e-14 - 0) % 360 is 360.0 in float64: x = nx.
    points = pd.DataFrame({"lon": [-1e-14], "lat": [0.0], "z": [1.0], "time": [time]})

    for method in ("linear", "nearest"):
        result = sample_points(path, points, ["TEMP"], z_kind="native", method=method)
        np.testing.assert_allclose(result["TEMP"], [0.0], atol=1e-9)


# --- a projected grid's edge nodes at their own lon/lat (#134) ---

_P = {"pole_lat": 90.0, "pole_lon": 0.0, "orientation": 0.0, "sync_x": 1.0}
_EDGE_GRIDS = {
    # The corner of HRRR's grid, NAMS Alaska's polar stereographic grid and a
    # coarse Lambert grid: mapping their node lon/lat back gives about half
    # the edge nodes an index up to 1e-12 cells outside the grid.
    "hrrr-corner": Grid(
        projection=Projection(
            **_P,
            sync_y=1.0,
            tangent_lat=38.5,
            tangent_lon=262.5,
            grid_size=3.0,
            cone_angle=38.5,
            sync_lat=21.1381,
            sync_lon=237.281,
        ),
        nx=60,
        ny=40,
    ),
    "polar-stereographic": Grid(
        projection=Projection(
            **_P,
            sync_y=1.0,
            tangent_lat=60.0,
            tangent_lon=210.0,
            grid_size=11.904,
            cone_angle=90.0,
            sync_lat=40.53,
            sync_lon=181.429,
        ),
        nx=40,
        ny=30,
    ),
    "lambert": make_lambert_grid(),
}


def _write_node_field(path, grid: Grid, time: pd.Timestamp) -> np.ndarray:
    """Write T02M = 100 * row + column on *grid*; return the field as stored."""
    rows, cols = np.mgrid[0 : grid.ny, 0 : grid.nx]
    with File(
        path,
        mode="w",
        source="TEST",
        grid=grid,
        vertical_axis=PressureAxis(levels=[0.0, 1000.0]),
    ) as arl:
        rs = arl.create_recordset(time, forecast=0)
        rs.create_datarecord(
            "T02M", level=0, forecast=0, data=(100.0 * rows + cols).astype(np.float32)
        )
    with File(path) as arl:
        return arl[0][(0, "T02M")].read()


def _edge_nodes(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    edge = np.zeros((grid.ny, grid.nx), dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    return np.nonzero(edge)


@pytest.mark.parametrize("name", list(_EDGE_GRIDS))
@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_sample_points_projected_edge_nodes_at_their_own_lon_lat(
    tmp_path, name, method
):
    """Every edge node sampled at its own lon/lat gives its own value (#134)."""
    grid = _EDGE_GRIDS[name]
    time = pd.Timestamp("2024-01-01 00:00")
    stored = _write_node_field(tmp_path / "edge.arl", grid, time)
    rows, cols = _edge_nodes(grid)
    coords = grid.calculate_coords()
    points = pd.DataFrame(
        {
            "lon": coords["lon"][1][rows, cols],
            "lat": coords["lat"][1][rows, cols],
            "z": 0.0,
            "time": time,
        }
    )

    result = sample_points(
        tmp_path / "edge.arl", points, ["T02M"], z_kind="native", method=method
    )

    np.testing.assert_allclose(result["T02M"], stored[rows, cols], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", list(_EDGE_GRIDS))
def test_sample_points_projected_just_outside_the_edge_is_nan(tmp_path, name):
    """A point 1e-3 cells outside the grid stays off it (#134)."""
    grid = _EDGE_GRIDS[name]
    time = pd.Timestamp("2024-01-01 00:00")
    _write_node_field(tmp_path / "edge.arl", grid, time)
    rows, cols = _edge_nodes(grid)
    dx = np.where(cols == 0, -1e-3, np.where(cols == grid.nx - 1, 1e-3, 0.0))
    dy = np.where(rows == 0, -1e-3, np.where(rows == grid.ny - 1, 1e-3, 0.0))
    step = grid.projection.grid_size * 1000.0
    to_lonlat = pyproj.Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    lon, lat = to_lonlat.transform((cols + dx) * step, (rows + dy) * step)
    points = pd.DataFrame({"lon": lon, "lat": lat, "z": 0.0, "time": time})

    for method in ("linear", "nearest"):
        result = sample_points(
            tmp_path / "edge.arl", points, ["T02M"], z_kind="native", method=method
        )
        assert result["T02M"].isna().all()


@pytest.mark.parametrize("sync_lon", [12.7, 0.1])
def test_sample_points_regional_latlon_first_column_at_its_own_lon(tmp_path, sync_lon):
    """
    A regional grid's first column at the longitude arl-met reports has values (#141).

    On these 0.1-degree grids ``open_dataset`` reports the first column a
    rounding error west of the origin (12.699999999999989), which modulo 360
    is a full turn east.
    """
    grid = Grid(
        projection=Projection(
            pole_lat=90.0,
            pole_lon=0.0,
            tangent_lat=0.1,
            tangent_lon=0.1,
            grid_size=0.0,
            orientation=0.0,
            cone_angle=0.0,
            sync_x=1.0,
            sync_y=1.0,
            sync_lat=40.1,
            sync_lon=sync_lon,
        ),
        nx=30,
        ny=20,
    )
    time = pd.Timestamp("2024-01-01 00:00")
    stored = _write_node_field(tmp_path / "regional.arl", grid, time)
    ds = arlmet.open_dataset(tmp_path / "regional.arl")
    lon0 = float(ds["lon"].values[0])
    assert lon0 < sync_lon  # the case: a rounding error west
    points = pd.DataFrame(
        {"lon": lon0, "lat": ds["lat"].values, "z": 0.0, "time": time}
    )
    west = pd.DataFrame(
        {"lon": sync_lon - 1e-3, "lat": ds["lat"].values, "z": 0.0, "time": time}
    )

    for method in ("linear", "nearest"):
        result = sample_points(
            tmp_path / "regional.arl", points, ["T02M"], z_kind="native", method=method
        )
        np.testing.assert_allclose(result["T02M"], stored[:, 0], rtol=0, atol=1e-6)
        # 0.01 cells west of the first column is still off the grid
        outside = sample_points(
            tmp_path / "regional.arl", west, ["T02M"], z_kind="native", method=method
        )
        assert outside["T02M"].isna().all()


# --- HYSPLIT's internal levels: sample_points(..., model_top=) (#144) ---

#: The axes HYSPLIT's metlvl.f was run on (written to small ARL files and read
#: by HYSPLIT's own METINI and METLVL).
_METLVL_AXES = {
    "sigma5": SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9, 0.8]),
    # HRRR's lowest 16 sigma levels: with a 300 m top ZPH1(9) = 8.88 (HYSPLIT 5.4.0+)
    # gives 11 levels from 5 m; 9.88 (5.3.x) gave 8 from 10 m (#271)
    "hrrr16": SigmaAxis(
        levels=[1.0, 0.999, 0.996, 0.9905, 0.981, 0.967, 0.949, 0.9275, 0.904, 0.8785]
        + [0.85, 0.8185, 0.784, 0.7465, 0.706, 0.6625]
    ),
    "sigma41": SigmaAxis(levels=[round(1.0 - 0.0245 * k, 4) for k in range(41)]),
    "pressure40": PressureAxis(levels=[0.0] + [1000.0 - 25.0 * k for k in range(39)]),
    "hybrid30": HybridAxis(
        levels=[1.0] + [2 * k + round(1.0 - k / 30.0, 4) for k in range(1, 30)]
    ),
    # heights Z* [m] (#153; a made-up file, since no real flag 3 file is on hand)
    "terrain24": TerrainAxis(
        levels=[0.0, 10.0, 30.0, 60.0, 100.0, 150.0, 220.0, 300.0, 400.0, 550.0]
        + [750.0, 1000.0, 1400.0, 2000.0, 2800.0, 3800.0, 5000.0, 6500.0, 8500.0]
        + [11000.0, 14000.0, 18000.0, 23000.0, 30000.0]
    ),
}


@pytest.mark.parametrize(
    ("axis", "model_top", "n", "abc", "zmdl"),
    [
        # HYSPLIT's levels.txt for each: NLVL, the grid's AA BB CC, ZMDL
        ("sigma5", 25000, 30, (30, -25, 5), 25000),
        ("sigma5", 10000, 19, (30, -25, 5), 25000),
        ("sigma5", 40000, 37, (30, -25, 5), 40000),
        ("sigma5", 3000, 11, (30, -25, 5), 25000),
        ("hrrr16", 300, 11, (2.5, 2.5, 0), 25000),
        ("sigma41", 25000, 51, (10, -10, 10), 25000),
        ("sigma41", 10000, 33, (10, -10, 10), 25000),
        ("sigma41", 40000, 46, (20, -15, 5), 40000),
        ("sigma41", 3000, 18, (10, -10, 10), 25000),
        ("pressure40", 25000, 41, (15, -5, 0), 25000),
        ("pressure40", 10000, 33, (10, -10, 10), 25000),
        ("pressure40", 40000, 46, (20, -15, 5), 40000),
        ("pressure40", 3000, 18, (10, -10, 10), 25000),
        ("hybrid30", 25000, 36, (20, -15, 5), 25000),
        ("hybrid30", 10000, 26, (15, -5, 0), 25000),
        ("hybrid30", 40000, 37, (30, -25, 5), 40000),
        ("hybrid30", 3000, 13, (20, -15, 5), 25000),
        ("terrain24", 25000, 30, (30, -25, 5), 25000),
        ("terrain24", 10000, 23, (20, -15, 5), 25000),
        ("terrain24", 40000, 37, (30, -25, 5), 40000),
        ("terrain24", 3000, 18, (10, -10, 10), 25000),
    ],
)
def test_internal_levels_are_hysplits(axis, model_top, n, abc, zmdl):
    from arlmet._ops.sample.internal import InternalLevels

    levels = InternalLevels._for_axis(_METLVL_AXES[axis], model_top)
    a, b, c = abc
    k = np.arange(1, n + 1)
    np.testing.assert_allclose(levels.heights, a * k * k + b * k + c)
    assert levels.zmdl == zmdl


def test_internal_level_position():
    from arlmet._ops.sample.internal import InternalLevels

    levels = InternalLevels(zmdl=25000.0, heights=np.array([10.0, 75.0, 200.0, 385.0]))
    z = np.array([0.0, 5.0, 10.0, 42.5, 75.0, 300.0, 385.0, 1000.0, -1.0, np.nan])
    k, f = levels._position(z, np.zeros_like(z))
    np.testing.assert_array_equal(k[:8], [0, 0, 0, 0, 1, 2, 2, 2])
    np.testing.assert_allclose(f[:8], [0, 0, 0, 0.5, 0, 100 / 185, 1, 1])
    assert np.isnan(f[8:]).all()  # below the ground, or no height
    # Over 5 km of terrain the levels are 0.8 times as high: 60 m is 75 m at 0 m.
    k, f = levels._position(np.array([60.0]), np.array([5000.0]))
    assert (k[0], f[0]) == (1, 0.0)


def test_internal_levels_from_a_file(tmp_path):
    from arlmet._ops.sample.internal import InternalLevels

    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    with File(path) as met:
        expected = InternalLevels._for_axis(met.vertical_axis, 40000.0)
        from_file = arlmet.internal_levels(met, model_top=40000.0)
    from_path = arlmet.internal_levels(path, model_top=40000.0)
    for levels in (from_file, from_path):
        np.testing.assert_array_equal(levels.heights, expected.heights)
        assert (levels.zmdl, levels.zmdlt) == (40000.0, 20000.0)
    assert arlmet.internal_levels(path).zmdl == 25000.0
    with pytest.raises(ValueError, match="read-only"):
        from_path.heights[0] = 0.0


def test_internal_levels_from_a_dataset_are_its_files(tmp_path):
    """A Dataset in open_dataset's layout gives the levels of the file it reads as."""
    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    ds = arlmet.open_dataset(path)

    from_dataset = arlmet.internal_levels(ds, model_top=40000.0)

    from_path = arlmet.internal_levels(path, model_top=40000.0)
    np.testing.assert_array_equal(from_dataset.heights, from_path.heights)
    assert (from_dataset.zmdl, from_dataset.zmdlt) == (from_path.zmdl, from_path.zmdlt)


@pytest.mark.parametrize("model_top", [0.0, -100.0, float("nan"), float("inf")])
def test_internal_levels_need_a_positive_model_top(tmp_path, model_top):
    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    with pytest.raises(ValueError, match="model_top"):
        arlmet.internal_levels(path, model_top=model_top)


def test_a_given_internal_grid_is_used_as_it_is(tmp_path):
    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    # A run's MESSAGE line "Internal grid parameters (nlvl,aa,bb,cc): 5 2.0 3.0 1.0"
    levels = arlmet.internal_levels(
        path, model_top=3000, internal_grid=(5, 2.0, 3.0, 1.0)
    )
    np.testing.assert_array_equal(levels.heights, [6.0, 15.0, 28.0, 45.0, 66.0])
    assert levels.zmdl == 25000.0
    picked = arlmet.internal_levels(path, model_top=3000)
    assert len(picked.heights) != 5  # not the grid arl-met would pick


@pytest.mark.parametrize(
    "grid",
    [
        (0, 5.0, 5.0, 0.0),
        (2.5, 5.0, 5.0, 0.0),
        (3.0, 5.0, 5.0, 0.0),
        (3, np.nan, 5.0, 0.0),
    ]
    + [(3, 5.0, -50.0, 0.0), (3, 5.0, 5.0, -20.0)],
)
def test_an_invalid_internal_grid_raises(tmp_path, grid):
    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    with pytest.raises(ValueError, match="internal_grid"):
        arlmet.internal_levels(path, internal_grid=grid)
    with pytest.raises(ValueError, match="internal_grid"):
        sample_points(
            path,
            _cell_points([(4.3, 7.6)], 400.0),
            ["TEMP"],
            z_kind="agl",
            internal_grid=grid,
        )


def test_internal_grid_applies_to_heights_on_internal_levels(tmp_path):
    path = tmp_path / "hilly.arl"
    write_hilly_file(path)
    points = _cell_points([(4.3, 7.6)], 400.0)
    grid = (5, 2.0, 3.0, 1.0)
    with pytest.raises(ValueError, match="internal_grid"):
        sample_points(
            path, points, ["TEMP"], internal_grid=grid, z_kind="agl", file_levels=True
        )


def test_internal_levels_heights_at_terrain():
    from arlmet._ops.sample.internal import InternalLevels

    levels = InternalLevels(zmdl=25000.0, heights=[10.0, 50.0, 120.0])
    np.testing.assert_allclose(levels.scale([0.0, 5000.0]), [1.0, 0.8])
    np.testing.assert_allclose(
        levels.heights_at([0.0, 5000.0]), [[10.0, 50.0, 120.0], [8.0, 40.0, 96.0]]
    )
    assert levels.heights_at(np.zeros((2, 3))).shape == (2, 3, 3)


class TestHysplitInternalLevels:
    """
    With model_top, sample_points gives HYSPLIT's values on its internal levels (#144).

    HYSPLIT fills its internal levels (heights ``a k**2 + b k + c`` at 0 m
    terrain, ``(ZMDL - zsfc) / ZMDL`` times that above a grid point's terrain)
    at every grid point and reads a particle linearly between the two levels
    around its sigma, ``1 - z / (ZMDL - zsfc)``. By hand here: the same from
    sample_points without model_top, which reads a grid point's own column at
    a height.
    """

    XY = [(4.3, 7.6), (10.75, 2.2), (15.5, 15.5)]
    VARIABLES = ["TEMP", "UWND", "VWND", "PRES", "SPHU", "pressure"]
    HEIGHTS = [3.0, 40.0, 150.0, 400.0, 900.0]

    @staticmethod
    def _by_hand(path, variables, z, *, model_top=25000.0, stagger=(0.0, 0.0), xy=XY):
        levels = arlmet.internal_levels(path, model_top=model_top)
        h, zmdl = levels.heights, levels.zmdl
        out = {name: [] for name in variables}
        for x, y in xy:
            terrain = sample_points(
                path, _cell_points([(x, y)], 0.0), ["SHGT"], z_kind="pressure"
            )
            internal = z * zmdl / (zmdl - float(terrain["SHGT"].iloc[0]))
            k = int(
                np.clip(np.searchsorted(h, internal, side="right") - 1, 0, len(h) - 2)
            )
            f = float(np.clip((internal - h[k]) / (h[k + 1] - h[k]), 0.0, 1.0))
            xs, ys = x + stagger[0], y + stagger[1]
            i, j = int(np.floor(xs)), int(np.floor(ys))
            wx, wy = xs - i, ys - j
            nodes = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
            weights = [(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy]
            at = [(a - stagger[0], b - stagger[1]) for a, b in nodes]
            # the terrain at each grid point (a staggered one's own, at its own column)
            node_terrain = sample_points(
                path, _cell_points(nodes, 0.0), ["SHGT"], z_kind="pressure"
            )["SHGT"]
            scale = (zmdl - node_terrain.to_numpy(dtype=float)) / zmdl
            lo = sample_points(
                path,
                _cell_points(at, h[k] * scale),
                variables,
                z_kind="agl",
                file_levels=True,
            )
            hi = sample_points(
                path,
                _cell_points(at, h[k + 1] * scale),
                variables,
                z_kind="agl",
                file_levels=True,
            )
            for name in variables:
                values = (1 - f) * lo[name].to_numpy() + f * hi[name].to_numpy()
                out[name].append(float(np.dot(weights, values)))
        return pd.DataFrame(out)

    def _check(self, path, variables, *, stagger=(0.0, 0.0), model_top=25000.0):
        for z in self.HEIGHTS:
            result = sample_points(
                path,
                _cell_points(self.XY, z),
                variables,
                z_kind="agl",
                model_top=model_top,
            )
            expected = self._by_hand(
                path, variables, z, model_top=model_top, stagger=stagger
            )
            for name in variables:
                np.testing.assert_allclose(
                    result[name], expected[name], rtol=1e-6, atol=1e-5, err_msg=name
                )

    def test_sigma_heights(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        self._check(path, self.VARIABLES)

    def test_values_are_on_the_public_levels(self, tmp_path):
        # At a grid point, a height on one of internal_levels' levels above its
        # ground reads that grid point's column at exactly that height.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        nodes = [(4.0, 7.0), (10.0, 2.0), (15.0, 15.0)]
        terrain = sample_points(
            path, _cell_points(nodes, 0.0), ["SHGT"], z_kind="pressure"
        )["SHGT"]
        levels = arlmet.internal_levels(path)
        heights = levels.heights_at(terrain.to_numpy(dtype=float))
        for k in (1, 3, 6):  # the file's own levels start above the first
            at = _cell_points(nodes, heights[:, k])
            hysplit = sample_points(path, at, ["TEMP", "UWND"], z_kind="agl")
            plain = sample_points(
                path, at, ["TEMP", "UWND"], z_kind="agl", file_levels=True
            )
            for name in ("TEMP", "UWND"):
                np.testing.assert_allclose(
                    hysplit[name], plain[name], rtol=1e-6, atol=1e-5, err_msg=name
                )

    def test_a_higher_model_top_scales_the_levels_less(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        self._check(path, ["TEMP", "UWND"], model_top=40000.0)
        low = sample_points(
            path, _cell_points(self.XY, 400.0), ["TEMP"], z_kind="agl", model_top=25000
        )
        high = sample_points(
            path, _cell_points(self.XY, 400.0), ["TEMP"], z_kind="agl", model_top=40000
        )
        assert not np.allclose(low["TEMP"], high["TEMP"], rtol=0, atol=1e-6)

    def test_wrf_winds_use_their_own_grid_points_terrain(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path, source="AWRF")
        self._check(path, ["UWND"], stagger=(0.5, 0.0))
        self._check(path, ["VWND"], stagger=(0.0, 0.5))

    def test_differs_from_the_height_at_each_grid_point(self, tmp_path):
        # Over uneven terrain the sigma surfaces and the internal levels move the
        # values away from reading every grid point at the point's own height.
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        points = _cell_points(self.XY, 400.0)
        plain = sample_points(path, points, ["TEMP"], z_kind="agl", file_levels=True)
        hysplit = sample_points(path, points, ["TEMP"], z_kind="agl", model_top=25000)
        assert np.abs(plain["TEMP"] - hysplit["TEMP"]).max() > 1e-3

    def test_below_the_first_internal_level_is_its_value(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        terrain = sample_points(
            path, _cell_points(self.XY, 0.0), ["SHGT"], z_kind="pressure"
        )["SHGT"]
        first = 10.0 * (25000.0 - terrain.to_numpy(dtype=float)) / 25000.0
        at_first = sample_points(
            path,
            _cell_points(self.XY, first),
            ["TEMP", "UWND"],
            z_kind="agl",
            model_top=25000,
        )
        for z in (0.0, 2.0, 5.0):
            low = sample_points(
                path,
                _cell_points(self.XY, z),
                ["TEMP", "UWND"],
                z_kind="agl",
                model_top=25000,
            )
            np.testing.assert_allclose(
                low[["TEMP", "UWND"]], at_first[["TEMP", "UWND"]], rtol=1e-6
            )

    def test_msl_is_above_the_ground_at_the_point(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        terrain = sample_points(
            path, _cell_points(self.XY, 0.0), ["SHGT"], z_kind="pressure"
        )["SHGT"]
        for z in self.HEIGHTS:
            agl = sample_points(
                path,
                _cell_points(self.XY, z),
                self.VARIABLES,
                z_kind="agl",
                model_top=25000,
            )
            msl = sample_points(
                path,
                _cell_points(self.XY, (terrain + z).to_numpy()),
                self.VARIABLES,
                z_kind="msl",
                model_top=25000,
            )
            np.testing.assert_allclose(
                msl[self.VARIABLES], agl[self.VARIABLES], rtol=1e-5
            )

    def test_a_file_input_passes_model_top(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        points = _cell_points(self.XY, 400.0)
        expected = sample_points(path, points, ["TEMP"], z_kind="agl", model_top=25000)
        with File(path) as met:
            result = sample_points(met, points, ["TEMP"], z_kind="agl", model_top=25000)
        pd.testing.assert_frame_equal(result, expected)

    def test_a_given_grid_replaces_the_one_arlmet_picks(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        points = _cell_points(self.XY, 400.0)
        picked = arlmet.internal_levels(path, model_top=25000)
        a, b, c = 30.0, -25.0, 5.0  # the grid it picks here, as MESSAGE prints it
        k = np.arange(1, len(picked.heights) + 1)
        np.testing.assert_array_equal(picked.heights, a * k * k + b * k + c)
        grid = (len(picked.heights), a, b, c)
        same = sample_points(path, points, ["TEMP"], z_kind="agl", internal_grid=grid)
        expected = sample_points(path, points, ["TEMP"], z_kind="agl")
        pd.testing.assert_frame_equal(same, expected)
        with File(path) as met:
            from_file = sample_points(
                met, points, ["TEMP"], z_kind="agl", internal_grid=grid
            )
        pd.testing.assert_frame_equal(from_file, expected)
        # Another grid is used as it is: a coarser one reads another value
        coarse = sample_points(
            path, points, ["TEMP"], z_kind="agl", internal_grid=(3, 500.0, 0.0, 100.0)
        )
        assert not np.allclose(coarse["TEMP"], expected["TEMP"])

    def test_pressure_levels_skip_a_level_below_the_first_internal_level(
        self, tmp_path
    ):
        # The 850 hPa level is 5 m above the 1455 m ground, below the first internal
        # level (10 m at 0 m terrain, 9.42 m here): prfprs skips it, so up to the
        # 800 hPa level (495 m) the profile is linear from the ground's values.
        path = tmp_path / "prs.arl"
        write_pressure_column_file(path, shgt=1455.0)
        z_800 = _PRS_HGTS[4] - 1455.0
        z = [2.0, 40.0, 300.0]
        points = pd.DataFrame(
            {**{k: [v] * 3 for k, v in _COLUMN_POINT.items()}, "z": z}
        )
        result = sample_points(
            path, points, ["TEMP", "UWND"], z_kind="agl", model_top=25000
        )
        first = 10.0 * (25000.0 - 1455.0) / 25000.0
        at = np.array([first, 40.0, 300.0])  # below the first level, its value
        np.testing.assert_allclose(
            result["TEMP"], _T02M + at / z_800 * (_PRS_TEMP[4] - _T02M), rtol=1e-6
        )
        np.testing.assert_allclose(
            result["UWND"], _U10M + at / z_800 * (_PRS_UWND[4] - _U10M), rtol=1e-5
        )
        # without model_top the 850 hPa level counts
        plain = sample_points(path, points, ["TEMP"], z_kind="agl", file_levels=True)
        assert abs(plain["TEMP"].iloc[1] - result["TEMP"].iloc[1]) > 1.0

    def test_above_the_top(self, tmp_path):
        # The column of write_column_file ends near 924 m. HYSPLIT's internal
        # levels over its 1300 m ground: (30 k**2 - 25 k + 5) * 0.948 m, so the
        # last below the top is the 6th, at 886 m.
        path = tmp_path / "column.arl"
        write_column_file(path)
        scale = (25000.0 - _SHGT) / 25000.0
        k = np.arange(1, 31)
        heights = (30.0 * k * k - 25.0 * k + 5.0) * scale
        dense = np.arange(0.0, 1500.0, 0.5)
        plain = _sample_column(path, ["TEMP"], list(dense))
        top = dense[np.isfinite(plain["TEMP"].to_numpy())].max()
        k_top = np.searchsorted(heights, top, side="right") - 1
        assert k_top == 5 and heights[k_top + 1] > top + 1.0

        names = ["TEMP", "UWND", "SPHU", "WWND", "pressure"]
        z = [float(heights[k_top]), 3000.0, 5000.0, 20000.0]
        points = pd.DataFrame(
            {**{key: [v] * 4 for key, v in _COLUMN_POINT.items()}, "z": z}
        )
        result = sample_points(path, points, names, z_kind="agl", model_top=25000)
        last = _sample_column(path, ["TEMP", "UWND"], [float(heights[k_top])])
        for name in ("TEMP", "UWND"):  # the last internal level's value, held
            np.testing.assert_allclose(result[name], last[name].iloc[0], rtol=1e-6)
        for name in ("SPHU", "WWND"):  # not carried above the top
            assert result[name].iloc[1:].isna().all()
        # pressure falls hydrostatically from level to level, dry above the first step
        on_levels = sample_points(
            path,
            pd.DataFrame(
                {
                    **{key: [v] * 4 for key, v in _COLUMN_POINT.items()},
                    "z": heights[k_top + 1 : k_top + 5],
                }
            ),
            ["pressure", "TEMP"],
            z_kind="agl",
            model_top=25000,
        )
        p = on_levels["pressure"].to_numpy(dtype=float)
        dz = np.diff(heights[k_top + 1 : k_top + 5])
        t = float(last["TEMP"].iloc[0])
        np.testing.assert_allclose(
            p[1:] / p[:-1], 1.0 - 9.80616 * dz / (287.04 * t), rtol=1e-6
        )
        # the first step, from the last internal level below the top, takes the
        # density there, from the virtual temperature (linear in height, CALCTV)
        from arlmet._ops.sample.column import column_for
        from arlmet._ops.sample.horizontal import build_plan

        with File(path) as met:
            rs = met[_COLUMN_TIME]
            plan = build_plan(
                rs.grid,
                np.array([_COLUMN_POINT["lon"]]),
                np.array([_COLUMN_POINT["lat"]]),
                method="nearest",
            )
            column = column_for(rs, plan, z_kind="agl", levels=None)
            assert column is not None
            tv = np.interp(
                heights[k_top], column.z_agl[0], column.virtual_temperature[0]
            )
        assert tv > t + 0.5  # the column is moist
        p_last = _sample_column(path, ["pressure"], [heights[k_top]])["pressure"]
        dz_first = heights[k_top + 1] - heights[k_top]
        np.testing.assert_allclose(
            p[0] / float(p_last.iloc[0]),
            1.0 - 9.80616 * dz_first / (287.04 * tv),
            rtol=1e-6,
        )
        # without model_top, above the top is NaN
        assert _sample_column(path, names, [3000.0]).loc[0, names].isna().all()

    def test_without_shgt_the_terrain_is_hysplits_estimate(self, tmp_path):
        # prfsig estimates the terrain from PRSS and the first level's temperature.
        def write(path, shgt):
            grid = make_test_grid()
            axis = SigmaAxis(levels=[1.0, 0.99, 0.95, 0.9])
            prss = np.linspace(800.0, 1020.0, grid.nx * grid.ny).reshape(
                grid.ny, grid.nx
            )
            temp1 = 283.0 + np.linspace(0.0, 5.0, grid.nx * grid.ny).reshape(
                grid.ny, grid.nx
            )
            with File(
                path, mode="w", source="TEST", grid=grid, vertical_axis=axis
            ) as arl:
                rs = arl.create_recordset(_COLUMN_TIME)
                f32 = np.float32
                if shgt is not None:
                    rs.create_datarecord(
                        "SHGT", level=0, forecast=0, data=shgt.astype(f32)
                    )
                rs.create_datarecord("PRSS", level=0, forecast=0, data=prss.astype(f32))
                rs.create_datarecord(
                    "T02M", level=0, forecast=0, data=(temp1 + 2).astype(f32)
                )
                for level in range(1, 4):
                    data = {
                        "PRES": prss * axis.levels[level],
                        "TEMP": temp1 - 3.0 * (level - 1),
                        "UWND": np.full_like(prss, 3.0 * level),
                    }
                    for name, values in data.items():
                        rs.create_datarecord(
                            name, level=level, forecast=0, data=values.astype(f32)
                        )
            return prss.astype(f32).astype(float), temp1.astype(f32).astype(float)

        prss, temp1 = write(tmp_path / "none.arl", None)
        estimate = np.where(
            prss <= 1013.0, np.log(1013.0 / prss) * 287.04 * temp1 / 9.80616, 0.0
        )
        write(tmp_path / "shgt.arl", estimate)
        points = _cell_points([(4.3, 7.6), (15.5, 15.5), (19.0, 19.0)], 300.0)
        for path in ("none.arl", "shgt.arl"):
            result = sample_points(
                tmp_path / path, points, ["TEMP", "UWND"], z_kind="agl", model_top=25000
            )
            if path == "none.arl":
                without = result
        pd.testing.assert_frame_equal(without, result, rtol=1e-5)

    def test_bad_arguments_raise(self, tmp_path):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        points = _cell_points(self.XY, 400.0)
        for top in (0.0, -10.0, np.nan):
            with pytest.raises(ValueError, match="model_top must be a positive"):
                sample_points(path, points, ["TEMP"], z_kind="agl", model_top=top)
        with pytest.raises(ValueError, match="file_levels=True takes no model_top"):
            sample_points(
                path, points, ["TEMP"], z_kind="agl", model_top=25000, file_levels=True
            )

    def test_the_default_is_10000_at_heights(self, tmp_path):
        # 36 pressure levels: the internal grid depends on the top (metlvl counts the
        # file's levels up to it), so a default of 25000 would give other values.
        path = tmp_path / "deep.arl"
        levels = [0.0, *map(float, range(1000, 140, -25))]
        write_hilly_file(path, flag=2, levels=levels, grid=make_test_grid(60, 60))
        points = _cell_points(self.XY, 400.0)
        names = ["TEMP", "UWND", "pressure"]
        np.testing.assert_array_equal(
            arlmet.internal_levels(path).heights,
            arlmet.internal_levels(path, model_top=10000).heights,
        )
        for z_kind in ("agl", "msl"):
            default = sample_points(path, points, names, z_kind=z_kind)
            given = sample_points(path, points, names, z_kind=z_kind, model_top=10000)
            pd.testing.assert_frame_equal(default, given)
            other = sample_points(path, points, names, z_kind=z_kind, model_top=25000)
            assert not np.allclose(default["TEMP"], other["TEMP"], atol=1e-6)
            own = sample_points(path, points, names, z_kind=z_kind, file_levels=True)
            assert not np.allclose(default["TEMP"], own["TEMP"], atol=1e-6)
        with File(path) as met:
            pd.testing.assert_frame_equal(
                sample_points(met, points, names, z_kind="agl"),
                sample_points(path, points, names, z_kind="agl"),
            )

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("model_top", 25000.0),
            ("internal_grid", (41, 15.0, -5.0, 0.0)),
            ("file_levels", True),
        ],
    )
    def test_a_height_option_at_pressures_and_native_warns_and_is_ignored(
        self, tmp_path, option, value
    ):
        path = tmp_path / "hilly.arl"
        write_hilly_file(path)
        for z_kind, z in (("pressure", 900.0), ("native", 1.5)):
            points = _cell_points(self.XY, z)
            default = sample_points(path, points, ["TEMP"], z_kind=z_kind)
            # a wrapper that forwards its own options gets the default's values
            with pytest.warns(UserWarning, match=f"{option} applies to heights") as w:
                given = sample_points(
                    path, points, ["TEMP"], z_kind=z_kind, **{option: value}
                )
            assert len(w) == 1
            pd.testing.assert_frame_equal(default, given)
            assert "model_top" not in given.attrs

    def test_the_default_on_a_terrain_following_file_is_10000(self, tmp_path):
        terrain = tmp_path / "terrain.arl"
        write_terrain_sampling_file(terrain, time=_COLUMN_TIME)
        # 110 m above the 200 m ground: internal levels around level 1 (99 m), where TEMP bends
        for z_kind, z in (("agl", 110.0), ("msl", 310.0)):
            points = _cell_points(self.XY, z)
            default = sample_points(terrain, points, ["TEMP"], z_kind=z_kind)
            top = sample_points(
                terrain, points, ["TEMP"], z_kind=z_kind, model_top=10000.0
            )
            none = sample_points(
                terrain, points, ["TEMP"], z_kind=z_kind, file_levels=True
            )
            pd.testing.assert_frame_equal(default, top)
            assert not np.allclose(default["TEMP"], none["TEMP"])


@pytest.mark.parametrize(
    "levels", [{"file_levels": True}, {"model_top": 25000}], ids=["file", "internal"]
)
@pytest.mark.parametrize("flag", [1, 2])
def test_at_a_grid_point_the_value_is_its_own_column(tmp_path, flag, levels):
    # Between grid points as HYSPLIT, on the file's levels or its internal ones.
    path = tmp_path / "hilly.arl"
    write_hilly_file(path, flag=flag)
    variables = ["TEMP", "UWND", "pressure"]
    points = _cell_points([(4.0, 7.0), (11.0, 2.0)], 150.0)
    linear = sample_points(path, points, variables, z_kind="agl", **levels)
    nearest = sample_points(
        path, points, variables, z_kind="agl", method="nearest", **levels
    )
    pd.testing.assert_frame_equal(linear, nearest)


# --- terrain-following (flag 3) files on HYSPLIT's internal levels (#153) ---

# Stored heights Z* [m] and uniform fields, so every grid point has one column.
_F3_LEVELS = [0.0, 100.0, 500.0, 2000.0]
_F3_SHGT, _F3_PRSS, _F3_T02M = 1000.0, 900.0, 290.0
_F3_TEMP = [288.0, 285.0, 275.0]
_F3_UWND = [2.0, 4.0, 8.0]
_F3_PRES = [889.0, 845.0, 690.0]
_F3_POINT = [(4.3, 7.6)]


def write_terrain_column_file(
    path, *, source="TEST", prss=True, pres=True, t02m=True, shgt=True
):
    """A terrain-following (flag 3) file whose fields are the same at every grid point."""
    grid = make_test_grid()
    full = lambda value: np.full((grid.ny, grid.nx), value, dtype=np.float32)  # noqa: E731
    with File(
        path,
        mode="w",
        source=source,
        grid=grid,
        vertical_axis=TerrainAxis(levels=_F3_LEVELS),
    ) as met:
        rs = met.create_recordset(_COLUMN_TIME)
        if shgt:
            rs.create_datarecord("SHGT", level=0, forecast=0, data=full(_F3_SHGT))
        if prss:
            rs.create_datarecord("PRSS", level=0, forecast=0, data=full(_F3_PRSS))
        if t02m:
            rs.create_datarecord("T02M", level=0, forecast=0, data=full(_F3_T02M))
        rs.create_datarecord("U10M", level=0, forecast=0, data=full(1.0))
        for level, (t, u, p) in enumerate(
            zip(_F3_TEMP, _F3_UWND, _F3_PRES, strict=True), start=1
        ):
            rs.create_datarecord("TEMP", level=level, forecast=0, data=full(t))
            rs.create_datarecord("UWND", level=level, forecast=0, data=full(u))
            if pres:
                rs.create_datarecord("PRES", level=level, forecast=0, data=full(p))


class TestTerrainFollowingInternalLevels:
    """
    A flag 3 file at heights is read as HYSPLIT's ``prfter`` fills its internal levels (#153).

    ``prfter`` puts a stored level ``Z*`` at ``Z* (1 - zsfc / ZMDLT)`` above the
    ground (``ZMDLT`` 20000 m, or ``ZMDL`` for RAMS), starts the column at the
    ground (``T02M``, ``U10M``, ``PRSS``) and interpolates every variable,
    pressure too, linearly in height. By hand here, on uniform fields.
    """

    @staticmethod
    def _by_hand(
        values, ground, z, *, model_top=25000.0, zmdlt=20000.0, terrain=_F3_SHGT
    ):
        from arlmet._ops.sample.internal import InternalLevels

        levels = InternalLevels._for_axis(TerrainAxis(levels=_F3_LEVELS), model_top)
        h, zmdl = levels.heights, levels.zmdl
        heights = np.array(_F3_LEVELS) * (1.0 - terrain / zmdlt)
        column = np.array([ground, *values])
        scale = (zmdl - terrain) / zmdl
        internal = z / scale
        k = int(np.clip(np.searchsorted(h, internal, side="right") - 1, 0, len(h) - 2))
        f = float(np.clip((internal - h[k]) / (h[k + 1] - h[k]), 0.0, 1.0))
        lo, hi = (np.interp(h[i] * scale, heights, column) for i in (k, k + 1))
        return lo + f * (hi - lo)

    def _sample(self, path, names, z, **kwargs):
        return sample_points(
            path, _cell_points(_F3_POINT, z), names, z_kind="agl", **kwargs
        )

    def test_values_are_prfters(self, tmp_path):
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path)
        for z in (3.0, 20.0, 300.0, 1200.0):
            result = self._sample(path, ["TEMP", "UWND", "PRES", "pressure"], z)
            expected = {
                "TEMP": self._by_hand(_F3_TEMP, _F3_T02M, z),
                "UWND": self._by_hand(_F3_UWND, 1.0, z),
                # linear in height, not in ln p
                "PRES": self._by_hand(_F3_PRES, _F3_PRSS, z),
                "pressure": self._by_hand(_F3_PRES, _F3_PRSS, z),
            }
            for name, value in expected.items():
                np.testing.assert_allclose(result[name], value, rtol=1e-6, err_msg=name)

    def test_model_top_is_taken(self, tmp_path):
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path)
        for top in (3000.0, 40000.0):
            result = self._sample(path, ["TEMP"], 300.0, model_top=top)
            expected = self._by_hand(_F3_TEMP, _F3_T02M, 300.0, model_top=top)
            np.testing.assert_allclose(result["TEMP"], expected, rtol=1e-6)

    def test_rams_scales_by_zmdl(self, tmp_path):
        from arlmet._ops.sample.internal import InternalLevels

        axis = TerrainAxis(levels=_F3_LEVELS)
        assert InternalLevels._for_axis(axis, 25000.0).zmdlt == 20000.0
        assert InternalLevels._for_axis(axis, 40000.0, source="RAMS").zmdlt == 40000.0
        path = tmp_path / "rams.arl"
        write_terrain_column_file(path, source="RAMS")
        result = self._sample(path, ["TEMP"], 300.0)
        expected = self._by_hand(_F3_TEMP, _F3_T02M, 300.0, zmdlt=25000.0)
        np.testing.assert_allclose(result["TEMP"], expected, rtol=1e-6)

    def test_above_the_top_temperature_is_held(self, tmp_path):
        from arlmet._ops.sample.internal import InternalLevels

        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path)
        h = InternalLevels._for_axis(TerrainAxis(levels=_F3_LEVELS), 25000.0).heights
        scale = (25000.0 - _F3_SHGT) / 25000.0
        top = _F3_LEVELS[-1] * (1.0 - _F3_SHGT / 20000.0)
        last = h[h * scale <= top][-1] * scale  # the last internal level below the top
        heights = np.array(_F3_LEVELS) * (1.0 - _F3_SHGT / 20000.0)
        held = np.interp(last, heights, [_F3_T02M, *_F3_TEMP])
        result = self._sample(path, ["TEMP", "pressure"], 3000.0)
        np.testing.assert_allclose(result["TEMP"], held, rtol=1e-6)
        # pressure falls on from the top, below the last level's
        assert result["pressure"].iloc[0] < _F3_PRES[-1]

    def test_without_t02m_the_ground_is_adiabatic(self, tmp_path):
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path, t02m=False)
        ground = _F3_TEMP[0] * (1.0 - _F3_LEVELS[1] / 20000.0) ** -0.286
        result = self._sample(path, ["TEMP"], 20.0)
        expected = self._by_hand(_F3_TEMP, ground, 20.0)
        np.testing.assert_allclose(result["TEMP"], expected, rtol=1e-6)

    def test_without_prss_the_surface_pressure_is_hysplits_estimate(self, tmp_path):
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path, prss=False)
        # prfmod's PRFA from SHGT and the first level's temperature
        p0 = 1013.0 * np.exp(-_F3_SHGT * 9.80616 / 287.04 / _F3_TEMP[0])
        result = self._sample(path, ["PRES", "pressure"], 20.0)
        expected = self._by_hand(_F3_PRES, p0, 20.0)
        np.testing.assert_allclose(result["PRES"], expected, rtol=1e-6)
        np.testing.assert_allclose(result["pressure"], expected, rtol=1e-6)

    def test_without_shgt_the_terrain_is_hysplits_estimate(self, tmp_path):
        # prfmod's PRFA from PRSS and the first level's temperature
        estimate = np.log(1013.0 / _F3_PRSS) * 287.04 * _F3_TEMP[0] / 9.80616
        path = tmp_path / "none.arl"
        write_terrain_column_file(path, shgt=False)
        result = self._sample(path, ["TEMP"], 300.0)
        expected = self._by_hand(_F3_TEMP, _F3_T02M, 300.0, terrain=estimate)
        np.testing.assert_allclose(result["TEMP"], expected, rtol=1e-6)
        # neither PRSS nor SHGT: HYSPLIT stops, and so does this
        neither = tmp_path / "neither.arl"
        write_terrain_column_file(neither, shgt=False, prss=False)
        with pytest.raises(ValueError, match="PRSS"):
            self._sample(neither, ["TEMP"], 300.0)

    def test_without_pres_pressure_is_nan(self, tmp_path):
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path, pres=False)
        result = self._sample(path, ["TEMP", "pressure"], 300.0)
        assert np.isfinite(result["TEMP"].iloc[0])
        assert np.isnan(result["pressure"].iloc[0])

    def test_with_file_levels_the_stored_levels_are_read(self, tmp_path):
        # The stored levels at prfter's heights, from the ground up (#440).
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path)
        heights = np.array(_F3_LEVELS) * (1.0 - _F3_SHGT / 20000.0)
        z = [*heights[1:], 10.0, 300.0]
        result = sample_points(
            path,
            _cell_points(_F3_POINT * len(z), z),
            ["TEMP", "pressure"],
            z_kind="agl",
            file_levels=True,
        )
        temp = np.interp(z, heights, [_F3_T02M, *_F3_TEMP])
        pres = np.interp(z, heights, [_F3_PRSS, *_F3_PRES])
        np.testing.assert_allclose(result["TEMP"], temp, rtol=1e-6)
        np.testing.assert_allclose(result["pressure"], pres, rtol=1e-6)

    def test_pres_at_a_pressure_is_that_pressure(self, tmp_path):
        # The coordinates are ln p, so PRES is too (#440).
        path = tmp_path / "flag3.arl"
        write_terrain_column_file(path)
        z = [895.0, 870.0, 845.0, 700.0]
        result = sample_points(
            path, _cell_points(_F3_POINT * len(z), z), ["PRES"], z_kind="pressure"
        )
        np.testing.assert_allclose(result["PRES"], z, rtol=1e-6)


@pytest.mark.parametrize("column", [False, True])
def test_interp_profiles_reads_in_chunks(monkeypatch, column):
    # The chunk loop only runs past 65,536 targets: a chunk of 2 runs it on 5.
    from arlmet._ops.sample import profile

    monkeypatch.setattr(profile, "_INTERP_CHUNK", 2)
    rng = np.random.default_rng(0)
    values = rng.random((3, 4)).astype(np.float32)
    coords = np.array([0.0, 1.0, 2.0, 3.0])
    targets = rng.uniform(0.0, 3.0, 5)
    rows = np.array([0, 2, 1, 2, 0])
    expected = [
        np.interp(t, coords, values[r]) for t, r in zip(targets, rows, strict=True)
    ]
    out = profile.interp_profiles(values, coords, targets, column=column, rows=rows)
    np.testing.assert_allclose(out, expected, rtol=1e-6)
    # one target per row when no rows are given
    out = profile.interp_profiles(values[rows], coords, targets, column=column)
    np.testing.assert_allclose(out, expected, rtol=1e-6)
