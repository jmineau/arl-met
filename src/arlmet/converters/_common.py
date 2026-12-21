"""What the converters share: the Conversion of a variable and the Dataset of a lat/lon grid."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Container, Hashable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from arlmet._grid import Grid, Projection, wrap_lons
from arlmet._xarray._coords import arl_dataset
from arlmet.vertical import PressureAxis, VerticalAxis

__all__ = [
    "Conversion",
    "field_variable",
    "latlon_dataset",
    "forecast_hours",
    "keep_shortest_step",
    "latlon_grid",
    "pressure_axis",
    "scalar_coord",
    "scalar_valid_time",
    "stack_times",
    "standardize",
    "surface_dataset",
    "warn_unless_hourly",
]

#: Standard gravity (m s-2), the WMO's: ECMWF and DWD divide geopotential by it.
GRAVITY = 9.80665

TIME_DIMS = ("valid_time", "time")
LEVEL_DIMS = ("pressure_level", "isobaricInhPa", "level")
LAT_DIMS = ("latitude", "lat")
LON_DIMS = ("longitude", "lon")


class Conversion(NamedTuple):
    """How one input variable becomes an ARL variable: ``ARL = input * scale``."""

    name: str
    scale: float
    units: str
    diff: str | None = None


def field_variable(
    da: xr.DataArray, field: Conversion, dims: tuple[str, ...]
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


def _pick(
    names: tuple[str, ...], available: Container[Hashable], what: str, label: str
) -> str:
    """Return the first of ``names`` in ``available``, or raise naming them."""
    for name in names:
        if name in available:
            return name
    raise ValueError(
        f"{label} has no {what} dimension (looked for {', '.join(names)})."
    )


def scalar_coord(ds: xr.Dataset, name: str) -> Any:
    """Return the value of a scalar coordinate of ``ds`` (any dtype), or None without one."""
    coord = ds.coords.get(name)
    if coord is None or coord.ndim != 0:
        return None
    return coord.values[()]


def scalar_valid_time(ds: xr.Dataset) -> pd.Timestamp:
    """Return ``ds``'s scalar ``valid_time`` coordinate, or raise ``ValueError``."""
    valid_time = scalar_coord(ds, "valid_time")
    if valid_time is None:
        raise ValueError(
            "Each Dataset needs a scalar 'valid_time', as cfgrib.open_datasets() "
            f"gives one per GRIB file; got one with dims {dict(ds.sizes)}."
        )
    return pd.Timestamp(valid_time)


def stack_times(
    found: Mapping[tuple[pd.Timestamp, str], xr.DataArray],
    times: Sequence[pd.Timestamp],
) -> xr.Dataset:
    """
    Join each field's time steps along ``time``, NaN where a time step lacks it.

    ``found`` maps (valid time, name) to the field at that time; the result
    has one variable per name, on ``times``.
    """
    variables = {}
    for name in sorted({name for _, name in found}):
        template = next(da for (_, other), da in found.items() if other == name)
        slices = [
            found[(time, name)]
            if (time, name) in found
            else xr.full_like(template, np.nan, dtype=template.dtype)
            for time in times
        ]
        try:
            variables[name] = xr.concat(slices, dim="time", join="exact")
        except ValueError as exc:
            raise ValueError(
                f"The time steps hold '{name}' on different grids or pressure levels."
            ) from exc
    return xr.Dataset(variables).assign_coords(
        time=pd.DatetimeIndex(list(times)).values
    )


def keep_shortest_step(
    found: dict[tuple[pd.Timestamp, str], tuple[pd.Timedelta, xr.DataArray]],
    key: tuple[pd.Timestamp, str],
    step: pd.Timedelta,
    da: xr.DataArray,
) -> None:
    """Record ``da`` at ``key`` (valid time, name) in ``found`` unless a shorter forecast step holds it."""
    kept = found.get(key)
    if kept is None or step < kept[0]:
        found[key] = (step, da)


def forecast_hours(
    upper: Mapping[tuple[pd.Timestamp, str], tuple[pd.Timedelta, Any]],
    times: Sequence[pd.Timestamp],
) -> list[int]:
    """Return each of ``times``' forecast hour: its shortest step in ``upper``, in whole hours (half an hour rounds up, as ``arw2arl`` does)."""
    return [
        int(
            min(step for (t, _), (step, _) in upper.items() if t == time)
            / pd.Timedelta("1h")
            + 0.5
        )
        for time in times
    ]


def surface_dataset(
    found: Mapping[tuple[pd.Timestamp, str], xr.DataArray],
    times: Sequence[pd.Timestamp],
    upper_ds: xr.Dataset,
    names: Iterable[str],
) -> xr.Dataset:
    """Return the single-level fields ``names`` in ``found`` as a :func:`standardize`'d Dataset, with none of them when ``found`` is empty."""
    if not found:
        return upper_ds.isel(level=0, drop=True)[[]]
    return standardize(
        stack_times(found, times), names, upper=False, label="single levels"
    )


def warn_unless_hourly(ds: xr.Dataset, what: str) -> None:
    """
    Warn when ``ds``'s ``TPP1`` holds one hour's precipitation but its time steps are not an hour apart.

    HYSPLIT divides ``TPP1`` by the minutes between steps (``advmet.f``), so at
    3-hourly steps it would read a third of that rate. *what* says what
    ``TPP1`` holds, for the message.
    """
    if "TPP1" not in ds or ds.sizes["time"] < 2:
        return
    hours = sorted(
        {float(h) for h in np.diff(ds["time"].values) / np.timedelta64(1, "h")}
    )
    if hours != [1.0]:
        warnings.warn(
            f"TPP1 is {what}, but the time steps are {', '.join(f'{h:g}' for h in hours)} "
            "hours apart: HYSPLIT divides TPP1 by the minutes between steps, so it "
            "would not read that rain rate. Give hourly time steps for wet deposition.",
            UserWarning,
            stacklevel=3,
        )


def _sorted(ds: xr.Dataset, dim: str, *, ascending: bool = True) -> xr.Dataset:
    """
    Return *ds* sorted along *dim*, without copying it when it is in order or reversed.

    ``sortby`` always copies the data; a converter's fields are in memory, so
    a reversed axis (latitudes from the north, as GRIB has them) is turned with
    a slice, which does not copy.
    """
    step = np.diff(ds[dim].values)
    if not ascending:
        step = -step
    if (step > 0).all():
        return ds
    if (step < 0).all():
        return ds.isel({dim: slice(None, None, -1)})
    return ds.sortby(dim, ascending=ascending)


def standardize(
    ds: xr.Dataset,
    names: Iterable[str],
    *,
    upper: bool,
    label: str,
    level_dims: tuple[str, ...] = LEVEL_DIMS,
    level_kind: str = "pressure-level",
) -> xr.Dataset:
    """
    Keep the variables ``names`` with dims ``time``, (``level``,) ``lat``, ``lon``.

    The coordinates are the valid times (``valid_time`` when there is one,
    as cfgrib gives a forecast's), the levels (the first of ``level_dims``
    the Dataset has: pressures in hPa by default), and the cell centers
    from south to north; every other coordinate (``number``, ``expver``,
    ``step``, ...) is dropped. A single time step or level may be a scalar coordinate.
    """
    if not isinstance(ds, xr.Dataset):
        raise TypeError(f"{label} must be an xarray.Dataset, got {type(ds).__name__}.")
    wanted = list(names)
    known = [name for name in wanted if name in ds.data_vars]
    if not known:
        raise ValueError(
            f"{label} holds none of the variables arlmet converts "
            f"({', '.join(wanted)}); found "
            f"{', '.join(map(str, ds.data_vars)) or 'none'}."
        )
    ds = ds[known]

    if not any(name in ds.dims for name in TIME_DIMS):
        # One time step, as a scalar coordinate.
        scalar = _pick(TIME_DIMS, ds.coords, "time", label)
        ds = ds.expand_dims(scalar)
    time_dim = _pick(TIME_DIMS, ds.dims, "time", label)
    if upper and not any(name in ds.dims for name in level_dims):
        # One level, as a scalar coordinate (cfgrib squeezes a single level).
        scalar = _pick(level_dims, ds.coords, level_kind, label)
        ds = ds.expand_dims(scalar, axis=1)
    valid = ds.coords.get("valid_time")
    times = (
        valid if valid is not None and valid.dims == (time_dim,) else ds[time_dim]
    ).values

    dims = {time_dim: "time"}
    coords: dict[str, np.ndarray] = {"time": pd.to_datetime(times).values}
    if upper:
        level_dim = _pick(level_dims, ds.dims, level_kind, label)
        dims[level_dim] = "level"
        coords["level"] = np.asarray(ds[level_dim].values, dtype=float)
    lat_dim = _pick(LAT_DIMS, ds.dims, "latitude", label)
    lon_dim = _pick(LON_DIMS, ds.dims, "longitude", label)
    dims[lat_dim], dims[lon_dim] = "lat", "lon"
    coords["lat"] = np.asarray(ds[lat_dim].values, dtype=float)
    coords["lon"] = np.asarray(ds[lon_dim].values, dtype=float)

    for name in known:
        extra = set(map(str, ds[name].dims)) - set(dims)
        if extra:
            hint = (
                " (a 'step' dimension: select or stack valid times first)"
                if "step" in extra
                else ""
            )
            raise ValueError(
                f"{label} variable '{name}' has dimensions {sorted(extra)} besides "
                f"time, {level_kind.replace('-', ' ') + ', ' if upper else ''}"
                f"latitude and longitude{hint}."
            )
        if dims.keys() - set(map(str, ds[name].dims)):
            raise ValueError(
                f"{label} variable '{name}' has dims {ds[name].dims}; expected "
                f"{tuple(dims)}."
            )

    renames = {old: new for old, new in dims.items() if old != new}
    ds = ds.drop_vars(list(ds.coords)).rename_dims(renames).assign_coords(coords)
    if pd.Index(ds["time"].values).has_duplicates:
        raise ValueError(f"{label} has repeated valid times.")
    return _sorted(ds, "lat")


def _step(values: npt.NDArray[np.float64], name: str, *, modulo: float | None) -> float:
    """Return the constant spacing of ``values``, or raise if it is not constant."""
    if values.size < 2:
        raise ValueError(
            f"The grid needs at least two {name} values, got {values.size}."
        )
    offsets = values - values[0]
    if modulo is not None:
        offsets = np.unwrap(offsets, period=modulo)
    step = float(offsets[-1] / (values.size - 1))
    regular = offsets[0] + step * np.arange(values.size)
    if step <= 0.0 or not np.allclose(offsets, regular, rtol=0.0, atol=1e-3 * step):
        raise ValueError(
            f"{name.capitalize()} values must increase in equal steps; got "
            f"steps from {np.diff(offsets).min():g} to {np.diff(offsets).max():g}."
        )
    return step


def latlon_grid(lat: npt.ArrayLike, lon: npt.ArrayLike) -> Grid:
    """
    Build the ARL grid of cell centers ``lat`` (south to north) and ``lon``.

    The grid is written as HYSPLIT's ``xtrct_grid`` and :meth:`arlmet.Grid.subset`
    write a lat/lon grid: ``sync_lat``/``sync_lon`` the first cell with the
    longitude in 0-360 east, ``pole_lat``/``pole_lon`` the last cell, so
    ``pole_lon`` passes 360 when the columns cross Greenwich from the east.
    Longitudes may wrap (``[350, 355, 0, 5]``); they must not cover more than
    one turn.
    """
    lat_arr = np.asarray(lat, dtype=float)
    lon_arr = np.asarray(lon, dtype=float)
    dlat = _step(lat_arr, "latitude", modulo=None)
    dlon = _step(lon_arr, "longitude", modulo=360.0)
    nx, ny = lon_arr.size, lat_arr.size
    if nx * dlon > 360.0 * (1 + 1e-6):
        raise ValueError(
            f"{nx} longitudes {dlon:g} degrees apart cover more than 360 degrees."
        )
    sync_lat = float(lat_arr[0])
    sync_lon = float(lon_arr[0] % 360.0)
    projection = Projection(
        pole_lat=sync_lat + (ny - 1) * dlat,
        pole_lon=sync_lon + (nx - 1) * dlon,
        tangent_lat=dlat,
        tangent_lon=dlon,
        grid_size=0.0,
        orientation=0.0,
        cone_angle=0.0,
        sync_x=1.0,
        sync_y=1.0,
        sync_lat=sync_lat,
        sync_lon=sync_lon,
    )
    return Grid(projection=projection, nx=nx, ny=ny)


def pressure_axis(pressures: Sequence[float]) -> VerticalAxis:
    """Return the ARL pressure axis (flag 2) of ``pressures`` [hPa], the surface first as 0."""
    return PressureAxis(levels=[0.0, *pressures])


def latlon_dataset(
    upper: xr.Dataset,
    surface: xr.Dataset,
    upper_fields: Mapping[str, Conversion],
    surface_fields: Mapping[str, Conversion],
    *,
    source: str,
    forecast_hours: Sequence[int] | None = None,
    labels: tuple[str, str],
    vertical_axis: Callable[[Sequence[float]], VerticalAxis] = pressure_axis,
) -> xr.Dataset:
    """
    Build the ARL Dataset from two :func:`standardize`'d Datasets.

    ``surface`` must be on ``upper``'s grid and hold each of its valid times;
    its other times are left out. Each variable of ``upper_fields`` and
    ``surface_fields`` the inputs hold is scaled and named as its
    :class:`Conversion` says. Levels are written from the largest ``level`` value
    up (the highest pressure, or the lowest model level), and their axis is
    ``vertical_axis`` of those values (by default pressure, flag 2).
    ``forecast_hours`` (one per valid time, else 0) is the index records'.
    """
    upper_label, surface_label = labels
    for axis in ("lat", "lon"):
        a, b = upper[axis].values, surface[axis].values
        if a.shape != b.shape or not np.allclose(wrap_lons(a - b), 0.0, atol=1e-6):
            raise ValueError(
                f"{upper_label} and {surface_label} are on different grids "
                f"({axis} differs)."
            )
    missing = pd.Index(upper["time"].values).difference(
        pd.Index(surface["time"].values)
    )
    if len(missing):
        raise ValueError(
            f"{surface_label} lacks {len(missing)} valid time(s) of {upper_label}, "
            f"the first {missing[0]}."
        )
    surface = surface.sel(time=upper["time"].values)
    upper = _sorted(upper, "level", ascending=False)

    grid = latlon_grid(upper["lat"].values, upper["lon"].values)
    axis = vertical_axis([float(value) for value in upper["level"].values])
    ds = arl_dataset(
        grid,
        axis,
        upper["time"].values,
        source=source,
        forecast_hours=forecast_hours,
    )

    upper = upper.drop_vars(["lat", "lon", "level", "time"])
    surface = surface.drop_vars(["lat", "lon", "time"])
    for name, field in upper_fields.items():
        if name in upper:
            ds[field.name] = field_variable(
                upper[name], field, ("time", "level", "lat", "lon")
            )
    for name, field in surface_fields.items():
        if name in surface:
            ds[field.name] = field_variable(
                surface[name], field, ("time", "lat", "lon")
            )
    return ds
