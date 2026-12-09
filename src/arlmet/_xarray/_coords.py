"""Encode and decode ARL grid and vertical axis as xarray coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from arlmet._grid import Grid, Projection
from arlmet._time import utc_times
from arlmet._version import __version__
from arlmet.vertical import VerticalAxis

__all__ = [
    "Field",
    "add_cf_spatial_attrs",
    "arl_dataset",
    "describe_mass_coupled_winds",
    "field_variable",
    "grid_from_coord",
    "grid_to_coord",
    "physical_coord_for_vaxis",
    "vaxis_from_coord",
]

PROJECTION_ATTRS = (
    "pole_lat",
    "pole_lon",
    "tangent_lat",
    "tangent_lon",
    "grid_size",
    "orientation",
    "cone_angle",
    "sync_x",
    "sync_y",
    "sync_lat",
    "sync_lon",
)

# (coord_name, attrs) by vertical flag. A flag-4 level stores the offset in hPa
# plus the sigma (HYSPLIT's ``4:hybrid``), which no CF coordinate describes.
_PHYS_COORD: dict[int, tuple[str, dict[str, str]]] = {
    1: ("sigma", {"standard_name": "atmosphere_sigma_coordinate", "units": "1"}),
    2: ("pressure", {"standard_name": "air_pressure", "units": "hPa"}),
    3: ("height", {"standard_name": "height", "units": "m"}),
    4: (
        "hybrid",
        {
            "description": "hybrid level: the whole part is the pressure offset "
            "in hPa and the fraction is sigma"
        },
    ),
    5: (
        "eta",
        {
            "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
            "units": "1",
        },
    ),
}


_CF_SPATIAL: dict[str, dict[str, str]] = {
    "lon": {"standard_name": "longitude", "units": "degrees_east", "axis": "X"},
    "lat": {"standard_name": "latitude", "units": "degrees_north", "axis": "Y"},
    "x": {"standard_name": "projection_x_coordinate", "units": "m", "axis": "X"},
    "y": {"standard_name": "projection_y_coordinate", "units": "m", "axis": "Y"},
}
# 2D auxiliary coords don't get 'axis' per CF conventions
_CF_SPATIAL_AUX: dict[str, dict[str, str]] = {
    "lon": {"standard_name": "longitude", "units": "degrees_east"},
    "lat": {"standard_name": "latitude", "units": "degrees_north"},
}


#: What each wind of a mass-coupled WRF file holds (``AWRF`` with ``MUU0`` and
#: ``MUV0``), as its ``description`` attribute. The Dataset keeps the stored
#: values; HYSPLIT (``metinp.f``) and :func:`arlmet.sample_points` decouple them.
_MASS_COUPLED_WINDS = {
    "UWND": (
        "WRF's time-averaged x-wind coupled to the column mass, as stored. HYSPLIT "
        "uses UWND * MSFU / MUU0 (m s-1)."
    ),
    "VWND": (
        "WRF's time-averaged y-wind coupled to the column mass, as stored. HYSPLIT "
        "uses VWND * MSFV / MUV0 (m s-1)."
    ),
    "WWND": (
        "WRF's time-averaged vertical motion coupled to the column mass, as stored. "
        "HYSPLIT uses WWND * MSFT / 100."
    ),
}


def add_cf_spatial_attrs(ds: xr.Dataset) -> xr.Dataset:
    """Add CF convention attrs to spatial coordinates of a Dataset."""
    updates: dict[str, xr.Variable] = {}
    for name in ("lon", "lat", "x", "y"):
        if name not in ds.coords:
            continue
        cvar = ds.coords[name].variable
        # lon/lat are aux (2D) when x/y also present
        is_aux = name in ("lon", "lat") and ("x" in ds.coords or "y" in ds.coords)
        base_attrs = _CF_SPATIAL_AUX[name] if is_aux else _CF_SPATIAL[name]
        merged = {**base_attrs, **cvar.attrs}
        updates[name] = xr.Variable(cvar.dims, cvar.data, attrs=merged)
    if updates:
        ds = ds.assign_coords(updates)
    return ds


def grid_to_coord(grid: Grid) -> xr.Variable:
    """Build a scalar ``arl_grid`` coordinate encoding ARL projection parameters."""
    proj = grid.projection
    attrs: dict[str, Any] = {"nx": grid.nx, "ny": grid.ny}
    attrs.update({name: getattr(proj, name) for name in PROJECTION_ATTRS})
    return xr.Variable((), 0, attrs=attrs)


def grid_from_coord(coord: xr.DataArray | xr.Variable) -> Grid:
    """Reconstruct a Grid from an ``arl_grid`` coordinate."""
    attrs = coord.attrs
    try:
        projection = Projection(
            **{name: float(attrs[name]) for name in PROJECTION_ATTRS}
        )
        nx = int(attrs["nx"])
        ny = int(attrs["ny"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Cannot reconstruct Grid: 'arl_grid' coordinate is missing expected attributes."
        ) from exc
    return Grid(projection=projection, nx=nx, ny=ny)


def physical_coord_for_vaxis(
    vaxis: VerticalAxis,
    level_indices: list[int],
) -> tuple[str, xr.Variable]:
    """
    Build the physical non-dimension coordinate for a Dataset field's level axis.

    Returns ``(coord_name, variable)`` where the variable has dims ``("level",)``
    and attrs encoding the coordinate system and surface reference value.
    The surface value (index 0) is stored in ``attrs["surface"]``; the coord
    values are the physical values at each requested (non-zero) level index.
    """
    coord_name, coord_attrs = _PHYS_COORD[vaxis.flag]
    all_levels = vaxis.levels
    surface_val = float(all_levels[0])
    values = np.asarray([all_levels[i] for i in level_indices], dtype=float)
    attrs: dict[str, Any] = {
        **coord_attrs,
        "surface": surface_val,
        "offset": vaxis.offset,
    }
    return coord_name, xr.Variable(("level",), values, attrs=attrs)


def vaxis_from_coord(
    flag: int,
    level_coord: xr.DataArray | xr.Variable,
    phys_coord: xr.DataArray | xr.Variable,
) -> VerticalAxis:
    """
    Reconstruct a VerticalAxis from the level coord and its physical coord.

    Used for the flat Dataset (``open_dataset``) case where the physical coord
    has dims ``("level",)`` and carries ``attrs["surface"]`` (the level-0 value).
    The axis is the surface followed by the Dataset's levels in coordinate
    order. A Dataset holding a subset of a file's levels therefore gets a
    compact axis (``level`` values ``[2, 5]`` become axis levels 1 and 2), which
    matches how :func:`arlmet.write_dataset` renumbers them.
    """
    surface = float(phys_coord.attrs["surface"])
    offset = float(phys_coord.attrs.get("offset", 0.0))
    level_ints = np.atleast_1d(np.asarray(level_coord.values, dtype=int)).tolist()
    if len(set(level_ints)) != len(level_ints):
        raise ValueError(f"'level' coordinate has repeated values: {level_ints}.")
    phys_values = np.atleast_1d(np.asarray(phys_coord.values, dtype=float)).tolist()
    return VerticalAxis.from_flag(flag, levels=[surface, *phys_values], offset=offset)


def _physical_level_coord(ds: xr.Dataset) -> xr.DataArray | None:
    """Return the physical coordinate on ``level`` (the one with ``attrs["surface"]``), or None."""
    for coord in ds.coords.values():
        if coord.dims == ("level",) and "surface" in coord.attrs:
            return coord
    return None


def _check_level_is_a_dimension(ds: xr.Dataset) -> None:
    """Raise if ``ds.isel(level=0)`` or ``ds.sel(level=1)`` left ``level`` a scalar."""
    if "level" in ds.coords and ds.coords["level"].ndim == 0:
        raise ValueError(
            "The 'level' coordinate is a scalar, so the Dataset has no vertical "
            "axis to write: keep 'level' a dimension, as ds.isel(level=[0]) does."
        )


def _extract_dataset_vertical_axis(
    ds: xr.Dataset,
    explicit_vertical_axis: VerticalAxis | None = None,
    *,
    fix: str = "open files with arlmet.open_dataset() or pass vertical_axis= to write_dataset()",
) -> VerticalAxis:
    """Resolve the file-wide vertical axis of a Dataset; *fix* ends the error messages."""
    _check_level_is_a_dimension(ds)
    if explicit_vertical_axis is not None:
        if not isinstance(explicit_vertical_axis, VerticalAxis):
            raise TypeError("vertical_axis must be a VerticalAxis instance.")
        return explicit_vertical_axis

    if "level" not in ds.coords:
        raise ValueError(
            "Surface-only datasets require an explicit vertical_axis= for write_dataset()."
        )

    flag = ds.attrs.get("vertical_flag")
    if flag is None:
        raise ValueError(f"Dataset is missing attrs['vertical_flag']; {fix}.")

    coord = _physical_level_coord(ds)
    if coord is not None:
        return vaxis_from_coord(int(flag), ds.coords["level"], coord)

    raise ValueError(
        f"Dataset is missing a physical level coordinate with attrs['surface']; {fix}."
    )


def _check_vertical_axis_agrees(ds: xr.Dataset, axis: VerticalAxis) -> None:
    """
    Raise if *axis* disagrees with the physical coordinate the Dataset carries.

    ``open_dataset`` gives the ``level`` dimension a physical coordinate
    (``pressure``, ``sigma``, ``height``, ``hybrid`` or ``eta``, with the surface value in
    ``attrs["surface"]``). The axis written to the file must be the one that
    coordinate describes: otherwise the data is labeled with other levels. A
    Dataset with no such coordinate has nothing to disagree with.
    """
    for name, coord in ds.coords.items():
        if coord.dims != ("level",) or "surface" not in coord.attrs:
            continue
        expected = _PHYS_COORD[axis.flag][0]
        if name != expected:
            raise ValueError(
                f"The Dataset's vertical coordinate '{name}' does not match the "
                f"vertical axis to write (flag {axis.flag}, a '{expected}' axis). Fix attrs['vertical_flag'] or vertical_axis=, or drop the "
                f"'{name}' coordinate."
            )
        values = np.asarray(coord.values, dtype=float)
        surface = float(coord.attrs["surface"])
        if not np.allclose(
            np.concatenate([[surface], values]), axis.levels, rtol=1e-6, atol=1e-6
        ):
            raise ValueError(
                f"The vertical axis to write has levels {axis.levels.tolist()}, but "
                f"the Dataset's '{name}' coordinate is {[surface, *values.tolist()]} "
                "(surface first). Writing it would label the data with other levels; "
                f"pass the matching vertical_axis= or drop the '{name}' coordinate."
            )
        return


def _extract_dataset_forecast_hours(
    ds: xr.Dataset, times: pd.DatetimeIndex
) -> list[int]:
    """Return one index-record forecast hour per dataset time step."""
    if "forecast_hour" in ds.data_vars:
        raise ValueError(
            "Dataset 'forecast_hour' is a data variable; it must be a coordinate "
            "(open_dataset() returns it as one). Use ds.set_coords('forecast_hour')."
        )
    if "forecast_hour" not in ds.coords:
        return [0] * len(times)

    forecast = ds["forecast_hour"]
    if forecast.dims != ("time",):
        raise ValueError("Dataset 'forecast_hour' must have dims ('time',).")

    coord_times = utc_times(forecast.coords["time"].to_index())
    if not coord_times.equals(times):
        raise ValueError(
            "Dataset 'forecast_hour' must align exactly with the dataset time coordinate."
        )

    return [int(value) for value in forecast.values.tolist()]


class Field(NamedTuple):
    """How one input variable becomes an ARL variable: ``ARL = input * scale``."""

    name: str
    scale: float
    units: str
    diff: str | None = None


def field_variable(
    da: xr.DataArray, field: Field, dims: tuple[str, ...]
) -> xr.Variable:
    """Scale ``da`` to the ARL field as float32, keeping a lazy array lazy where possible."""
    if field.scale != 1.0:
        da = da * field.scale
    variable = da.transpose(*dims).variable.astype(np.float32, copy=False)
    attrs: dict[str, str] = {"units": field.units}
    if field.diff is not None:
        attrs["diff"] = field.diff
    variable.attrs = attrs
    return variable


def describe_mass_coupled_winds(ds: xr.Dataset) -> None:
    """Set the ``description`` of each mass-coupled WRF wind in ``ds`` (in place)."""
    for name, description in _MASS_COUPLED_WINDS.items():
        if name in ds:
            ds[name].attrs["description"] = description


def arl_dataset(
    grid: Grid,
    vertical_axis: VerticalAxis,
    times: npt.ArrayLike,
    *,
    source: str,
    forecast_hours: Sequence[int] | None = None,
    levels: Sequence[int] | None = None,
) -> xr.Dataset:
    """
    Return an empty Dataset in :func:`arlmet.open_dataset`'s layout, to add fields to.

    It has the grid's coordinates and ``arl_grid``, ``time``, the index records'
    ``forecast_hour`` (0 unless given, at most 999, the most an index record
    holds, as HYSPLIT's ``pakrec`` caps it), ``level`` with the physical
    coordinate of ``vertical_axis`` (whose first level is the surface), and the
    ``source``, ``vertical_flag`` and ``arlmet_version`` attrs. ``levels`` are
    the ARL level numbers above the surface to keep (by default 1 to N); with
    none there is no ``level`` coordinate.
    """
    times = np.asarray(times)
    level_numbers = (
        list(range(1, len(vertical_axis.levels))) if levels is None else list(levels)
    )
    hours = (
        np.zeros(len(times), dtype=int)
        if forecast_hours is None
        else np.minimum(forecast_hours, 999)
    )
    ds = add_cf_spatial_attrs(xr.Dataset(coords=grid.calculate_coords()))
    ds = ds.assign_coords(
        time=xr.Variable("time", times, attrs={"standard_name": "time", "axis": "T"}),
        forecast_hour=xr.Variable(
            "time",
            np.asarray(hours, dtype=int),
            attrs={
                "long_name": "ARL index record forecast hour",
                "description": (
                    "Forecast hour stored in the INDX record for each time step. "
                    "Individual variable record forecasts may differ and are not "
                    "represented in this Dataset; arlmet.File reads them."
                ),
                "units": "hours",
            },
        ),
        arl_grid=grid_to_coord(grid),
    )
    if level_numbers:
        phys_name, phys_coord = physical_coord_for_vaxis(vertical_axis, level_numbers)
        level = xr.Variable(
            "level", level_numbers, attrs={"standard_name": "model_level_number"}
        )
        ds = ds.assign_coords({"level": level, phys_name: phys_coord})
    ds.attrs["source"] = source
    ds.attrs["vertical_flag"] = vertical_axis.flag
    ds.attrs["arlmet_version"] = __version__
    return ds
