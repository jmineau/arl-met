"""Open and write ARL files as xarray Datasets."""

from __future__ import annotations

import os
import warnings
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from xarray.core import indexing

from arlmet._exceptions import ARLFormatWarning, summarize_uniform_fields
from arlmet._grid import Grid, wrap_lons
from arlmet._header import (
    MAX_MODEL_LEVELS,
    check_level_count,
    check_year,
    record_length_from_grid,
)
from arlmet._indexrecord import _check_index_fits, _index_bytes
from arlmet._io import atomic_output, reject_same_file
from arlmet._ops.sample.fields import mass_coupled
from arlmet._ops.subset import normalize_levels, resolve_window, select_records
from arlmet._time import ensure_timestamp, utc_times
from arlmet.record import _check_variable_name
from arlmet.vertical import VerticalAxis

from ._backend import ArlVariableArray
from ._coords import (
    _check_vertical_axis_agrees,
    _extract_dataset_forecast_hours,
    _extract_dataset_vertical_axis,
    arl_dataset,
    describe_mass_coupled_winds,
    grid_from_coord,
)

if TYPE_CHECKING:
    from arlmet._file import File
    from arlmet.record import DataRecord

__all__ = ["open_dataset", "write_dataset"]


def _build_dataset_from_file(
    met: File,
    *,
    drop_variables: str | Iterable[str] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    bbox_crs: Any = None,
    levels: Iterable[int] | None = None,
) -> xr.Dataset:
    """Build an xarray Dataset from an open ARL File handle."""
    if isinstance(drop_variables, str):
        drop_variables = [drop_variables]
    drop_variables_set: set[str] = set(drop_variables or [])
    window = resolve_window(met, bbox, bbox_crs)
    read_window = None if bbox is None else window
    selected_grid = met.grid if bbox is None else met.grid.subset(window)
    requested_levels = (
        None if levels is None else normalize_levels(met.vertical_axis, levels)
    )
    requested_level_set = None if requested_levels is None else set(requested_levels)

    selected_recordsets: list[tuple[pd.Timestamp, int | None, list[DataRecord]]] = []
    present_levels: set[int] = set()

    for time in met.times:
        recordset = met[time]
        selected_records = [
            record
            for record in select_records(recordset.records, levels=requested_level_set)
            if record.variable not in drop_variables_set
        ]
        if not selected_records:
            continue

        for record in selected_records:
            present_levels.add(record.level)
        selected_recordsets.append(
            (ensure_timestamp(time), recordset.forecast, selected_records)
        )

    selected_levels = (
        list(requested_levels)
        if requested_levels is not None
        else sorted(present_levels)
    )
    level_pos = {level: pos for pos, level in enumerate(selected_levels)}

    times: list[pd.Timestamp] = []
    index_forecasts: list[int] = []
    records_by_variable: dict[str, dict[tuple[int, int], Any]] = defaultdict(dict)

    for time_pos, (time, _index_forecast, selected_records) in enumerate(
        selected_recordsets
    ):
        times.append(time)
        index_forecasts.append(0 if _index_forecast is None else int(_index_forecast))
        for record in selected_records:
            records_by_variable[record.variable][
                (time_pos, level_pos[record.level])
            ] = record

    # The surface (level 0) is its own variables' only level, not a 'level' value.
    upper_pos = [pos for pos, level in enumerate(selected_levels) if level != 0]
    sfc_pos = level_pos.get(0)
    ds = arl_dataset(
        selected_grid,
        met.vertical_axis,
        pd.DatetimeIndex(times),
        source=met.source,
        forecast_hours=index_forecasts,
        levels=[selected_levels[pos] for pos in upper_pos],
    )

    shape = (len(times), len(selected_levels), selected_grid.ny, selected_grid.nx)
    dims = ("time", "level", *selected_grid.dims)
    for name in sorted(records_by_variable):
        records = records_by_variable[name]
        backend = ArlVariableArray(records=records, shape=shape, window=read_window)
        variable = xr.Variable(dims, indexing.LazilyIndexedArray(backend))
        surface_only = sfc_pos is not None and all(z == sfc_pos for (_, z) in records)
        variable = variable.isel(level=sfc_pos if surface_only else upper_pos)
        # The values already include the DIF records; naming the first one
        # lets write_dataset write that DIF record again.
        for record in records.values():
            if record.diffs:
                variable.attrs["diff"] = record.diffs[0].variable
                break
        ds[name] = variable
    if met.times and mass_coupled(met[met.times[0]]):
        describe_mass_coupled_winds(ds)
    return ds


def _read_slice(
    transposed: xr.DataArray, time_index: int, slot: int | None
) -> np.ndarray:
    """Read one 2D slice of a variable as float32 (``slot`` on ``level``)."""
    selected = (
        transposed.isel(time=time_index)
        if slot is None
        else transposed.isel(time=time_index, level=slot)
    )
    return np.asarray(selected.values, dtype=np.float32)


def _check_grid_coords(ds: xr.Dataset, grid: Grid) -> None:
    """
    Raise if a horizontal coordinate of *ds* disagrees with the grid it will be written on.

    The file's grid comes from ``arl_grid`` alone, so an edited ``lat``, ``lon``,
    ``x`` or ``y`` would otherwise be dropped without a word. A coordinate whose
    shape differs is left to the dimension size check. Longitudes compare modulo
    360 degrees.
    """
    # Tolerances sit far below a cell and above float32 storage error.
    spacing = grid.projection.grid_size * 1000
    tolerance = {"lat": 1e-4, "lon": 1e-4, "x": 1e-3 * spacing, "y": 1e-3 * spacing}
    for name, (_, expected) in grid.calculate_coords().items():
        if name not in ds.coords:
            continue
        actual = np.asarray(ds.coords[name].values, dtype=float)
        if actual.shape != expected.shape:
            continue
        diff = actual - expected
        if name == "lon":
            diff = wrap_lons(diff)
        worst = float(np.nanmax(np.abs(diff))) if diff.size else 0.0
        if not worst <= tolerance[name]:
            raise ValueError(
                f"Dataset coordinate '{name}' disagrees with the 'arl_grid' "
                f"coordinate by up to {worst:g}; write_dataset() writes the grid "
                f"that 'arl_grid' describes. Set '{name}' back to the grid's "
                "values or drop it."
            )


def open_dataset(
    filename_or_obj: File | str | os.PathLike[str],
    *,
    drop_variables: str | Iterable[str] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    bbox_crs: Any = None,
    levels: Iterable[int] | None = None,
) -> xr.Dataset:
    """
    Open an ARL meteorology file as an xarray Dataset.

    Surface-only variables (e.g. ``SHGT``, ``T02M``, ``PRSS``) have dimensions
    ``(time, lat, lon)`` with no ``level`` dimension. Upper-air variables
    (e.g. ``UWND``, ``VWND``, ``TEMP``) have dimensions
    ``(time, level, lat, lon)``. An upper-air variable stored on only some
    levels (or times) is NaN where the file has no record for it, and so is a
    record flagged missing.

    The ``level`` coordinate holds the file's ARL level indices (surface is 0,
    so upper-air levels start at 1). With ``levels=`` the kept levels keep their
    original indices, which may therefore have gaps.

    The ``forecast_hour(time)`` coordinate holds each time step's forecast
    hour, the one its index record stores. A data record's own forecast hour
    can differ (an accumulated field taken from a 6-hour forecast may say 6
    where the index record says 0), but it is not represented here: HYSPLIT
    reads a data record's forecast hour only as the missing flag, and the hour
    it uses is the index record's. :attr:`arlmet.DataRecord.forecast` reads a
    record's own hour.

    Values are as the file stores them. On a mass-coupled WRF file (source
    ``AWRF`` with ``MUU0`` and ``MUV0``, the time-averaged winds of
    ``arw2arl``) ``UWND``, ``VWND`` and ``WWND`` are coupled to the column
    mass, and their ``description`` attribute gives the conversion HYSPLIT
    makes (``UWND * MSFU / MUU0``, ...); :func:`arlmet.sample_points` returns
    the converted winds.

    ARL metadata is accessible via the ``.arl`` accessor::

        ds = arlmet.open_dataset("met.arl")
        ds.arl.grid  # Grid object (survives isel/sel)
        ds.arl.vertical_axis  # VerticalAxis
        ds.isel(level=[0])  # level 1, the first upper level; sfc vars unchanged

    Parameters
    ----------
    filename_or_obj : path-like or File
        The ARL file: a path, or an open :class:`~arlmet.File`, which is left
        open for the caller (the Dataset reads its values lazily, reopening the
        file if it is closed).
    drop_variables : str or iterable of str, optional
        Variable name(s) to omit from the resulting dataset.
    bbox : tuple[float, float, float, float], optional
        Geographic bounding box ``(west, south, east, north)`` in degrees.
        On a projected grid the crop is the smallest rectangle of cells
        that holds the box's part on the grid (:meth:`arlmet.Grid.window_from_bbox`).
    bbox_crs : pyproj.CRS or str, optional
        The coordinate reference system ``bbox`` is in (``"EPSG:32612"``,
        anything :meth:`pyproj.CRS.from_user_input` takes), making the box
        ``(xmin, ymin, xmax, ymax)`` in its units; the default is degrees
        (:meth:`arlmet.Grid.window_from_bbox`).
    levels : iterable of int, optional
        ARL level indices to keep.

    Returns
    -------
    xarray.Dataset
        ``attrs`` holds ``source``, ``vertical_flag`` and ``arlmet_version``,
        the arlmet version that built the Dataset. Each ``DIF*`` record is
        added into its parent's values, and the parent variable's
        ``attrs["diff"]`` names it, so :func:`arlmet.write_dataset` writes it
        again.
    """
    from arlmet._file import open_file

    with open_file(filename_or_obj) as met:
        ds = _build_dataset_from_file(
            met,
            drop_variables=drop_variables,
            bbox=bbox,
            bbox_crs=bbox_crs,
            levels=levels,
        )
    # xarray convention: remember where the data came from (write_dataset uses
    # it to refuse overwriting the file a lazy Dataset still reads from).
    ds.encoding["source"] = os.fspath(met.path)
    return ds


def write_dataset(
    ds: xr.Dataset,
    filename_or_obj: str | os.PathLike[str],
    *,
    vertical_axis: VerticalAxis | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Write a simple flat Dataset representation to an ARL file.

    This writer supports the common-case Dataset contract returned by
    ``open_dataset()``:

    - surface variables use dims ``(time, y, x)`` or ``(time, lat, lon)``
    - upper-air variables use dims ``(time, level, y, x)`` or ``(time, level, lat, lon)``
    - all upper-air variables share the same ``level`` coordinate

    Upper-air levels are written in ``level`` coordinate order, which must
    increase (from the ground up, as the file's levels do), and renumbered
    ``1..N`` (surface is 0), so a Dataset holding a subset of a file's levels
    (e.g. from ``open_dataset(levels=...)`` or ``ds.sel(level=...)``) is
    written as a compact file, like :func:`arlmet.extract_subset` does.

    Every (variable, level) that holds data at some time step is written at
    every time step, so each time step has the same records. Where its slice
    at a time step is entirely NaN (as a record flagged missing in the source
    file reads), the record is written flagged missing, as HYSPLIT's writer
    leaves a record it never fills (``pakini.f``: forecast hour -1, no values),
    and HYSPLIT skips it. A (variable, level) that is NaN at every time step
    gets no record: that is how :func:`open_dataset` represents a variable
    stored on only some levels. Finding which slices hold data takes one pass
    over the values before anything is written, so a lazy Dataset (as
    :func:`open_dataset` returns) reads each slice twice.

    The ``forecast_hour(time)`` coordinate gives each time step's index-record
    forecast hour, and every record of that time step is written with it (0
    when the coordinate is absent; 999 for a larger hour, the most an index
    record holds, as HYSPLIT's ``pakrec`` caps it). A file whose records carry their own
    forecast hours is rewritten with the time step's hour in each; HYSPLIT
    reads a data record's forecast hour only as the missing flag, so this does
    not change what it reads. To write per-record hours, use
    :meth:`arlmet.RecordSet.create_datarecord`.

    A variable whose ``attrs["diff"]`` names a ``DIF*`` record is written with
    that DIF record after it on each level (see
    :meth:`arlmet.RecordSet.create_datarecord`). The name must be one
    HYSPLIT's name table pairs with the variable: ``DIFW`` for ``WWND`` or
    ``DZDT`` and ``DIFT`` for ``TKEN`` or ``TKEU`` above the surface, any
    ``DIF*`` name for ``TPP*`` or ``PRT*`` at the surface.
    :func:`arlmet.open_dataset` sets ``attrs["diff"]`` on each variable whose
    records have a ``DIF*`` record, so an opened Dataset keeps its DIF records
    when written back.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset in the layout returned by :func:`open_dataset`.
    filename_or_obj : path-like
        Output ARL file path. An existing file is kept (see ``overwrite``), and
        the path must not be the file ``ds`` was opened from.
    vertical_axis : VerticalAxis, optional
        Vertical axis to write. By default it is rebuilt from the Dataset's
        ``level`` coordinates. Required for surface-only Datasets; otherwise it
        must have one level per ``level`` coordinate value plus the surface,
        and agree with the Dataset's ``pressure``, ``sigma``, ``height``,
        ``hybrid`` or ``eta`` coordinate when it has one.
    overwrite : bool, default False
        Replace an existing file. By default an existing file is returned as
        it is, without checking the Dataset, so a rerun skips finished work;
        nothing checks that it came from this Dataset.

    Returns
    -------
    pathlib.Path
        The output path, ``Path(filename_or_obj)``.

    Raises
    ------
    ValueError
        If the Dataset does not match the layout above (including a ``lat``,
        ``lon``, ``y`` or ``x`` coordinate that does not increase), has no time
        steps, its times do not increase (HYSPLIT reads the time steps in file
        order) or are not evenly spaced (HYSPLIT stops where the spacing
        changes, as :func:`arlmet.concat` refuses), a time is outside 1940 to 2039 (a label's two-digit year cannot
        hold it), a ``lat``, ``lon``, ``x`` or ``y`` coordinate disagrees with
        the grid the ``arl_grid`` coordinate describes, the vertical axis
        disagrees with the Dataset's own vertical coordinate or has more than
        99 levels above the surface (a record's header numbers its level in
        two characters), a slice is partly NaN
        or non-finite, an ``attrs["diff"]`` name
        is not one the name table pairs with its variable, the grid is too
        small for the file's index record (a larger bbox, or fewer levels or
        variables, fits it), or ``filename_or_obj`` is the file ``ds`` was
        opened from.

    Warns
    -----
    ARLFormatWarning
        Once, for the uniform fields below ARL's packing precision (they read
        back as zero past the first column), and when the vertical axis has
        more than 98 levels above the surface, the most HYSPLIT reads; the
        file is written either way.

    Notes
    -----
    The file is written to a temporary file next to ``filename_or_obj`` and
    renamed into place once complete, so an interrupted write never leaves a
    truncated file under the final name.
    """
    from arlmet._file import File, _uneven_step

    if not isinstance(ds, xr.Dataset):
        raise TypeError("write_dataset() requires an xarray.Dataset.")
    if "source" in ds.encoding:
        reject_same_file(ds.encoding["source"], filename_or_obj)
    if not overwrite and Path(filename_or_obj).is_file():
        return Path(filename_or_obj)

    if "time" not in ds.coords:
        raise ValueError("Dataset must define a 'time' coordinate.")
    times = utc_times(ds.coords["time"].to_index())
    if len(times) == 0:
        raise ValueError("Dataset has no time steps to write.")
    if times.is_monotonic_increasing and (uneven := _uneven_step(list(times))):
        raise ValueError(
            f"The time steps are not evenly spaced: {uneven} HYSPLIT stops "
            "reading where the spacing changes; write each evenly spaced run "
            "to its own file."
        )

    source = ds.attrs.get("source")
    if not isinstance(source, str) or not source:
        raise ValueError("Dataset is missing attrs['source'].")

    if "arl_grid" not in ds.coords:
        raise ValueError("Dataset is missing an 'arl_grid' coordinate.")
    grid = grid_from_coord(ds.coords["arl_grid"])
    h_dims = grid.dims

    resolved_vertical_axis = _extract_dataset_vertical_axis(ds, vertical_axis)
    n_upper_levels = ds.sizes.get("level", 0)
    if n_upper_levels and len(resolved_vertical_axis.levels) != n_upper_levels + 1:
        raise ValueError(
            f"vertical_axis has {len(resolved_vertical_axis.levels)} levels, but the "
            f"Dataset needs {n_upper_levels + 1} (the surface plus one per 'level' "
            "coordinate value)."
        )
    # Levels are written in Dataset order, which must be the file's: ground up.
    if "level" in ds.coords and not (np.diff(ds.coords["level"].values) > 0).all():
        raise ValueError(
            "The 'level' coordinate must increase, from the ground up, as the "
            "file's levels do; sort the Dataset first, e.g. ds.sortby('level')."
        )
    _check_vertical_axis_agrees(ds, resolved_vertical_axis)
    check_level_count(len(resolved_vertical_axis.levels) - 1)
    if len(resolved_vertical_axis.levels) - 1 > MAX_MODEL_LEVELS:
        warnings.warn(
            f"HYSPLIT reads at most {MAX_MODEL_LEVELS} levels above the surface "
            f"(its MLVL, 99, counts the surface too); the file has "
            f"{len(resolved_vertical_axis.levels) - 1}, and HYSPLIT 5.3 and "
            "later stop on it.",
            ARLFormatWarning,
            stacklevel=2,
        )
    check_year(times.min().year)
    check_year(times.max().year)
    forecast_hours = _extract_dataset_forecast_hours(ds, times)

    data_vars = list(ds.data_vars)
    if not data_vars:
        raise ValueError("Dataset contains no data variables to write.")

    diff_names: dict[str, str] = {}
    for name in data_vars:
        da = ds[str(name)]
        diff_name = da.attrs.get("diff")
        if diff_name is None:
            continue
        if not isinstance(diff_name, str) or not diff_name:
            raise ValueError(
                f"Variable '{name}' attrs['diff'] must be a non-empty string when provided."
            )
        if not diff_name.startswith("DIF"):
            raise ValueError(
                f"Variable '{name}' attrs['diff'] must start with 'DIF', got '{diff_name}'."
            )
        diff_names[str(name)] = diff_name

    # Check each variable and list its slots: (position on the ``level``
    # dimension, ARL level index), or (None, 0) for a surface variable.
    variables: list[tuple[str, xr.DataArray, list[tuple[int | None, int]]]] = []
    for var_name in data_vars:
        var_name = str(var_name)
        _check_variable_name(var_name)
        if var_name.startswith("DIF"):
            raise ValueError(
                "Dataset DIF generation is parent-led; set attrs['diff'] on the parent variable instead of writing a DIF* data variable."
            )

        da = ds[var_name]
        for dim, size in zip(h_dims, (grid.ny, grid.nx), strict=True):
            if dim not in da.dims:
                raise ValueError(
                    f"Variable '{var_name}' is missing horizontal dimension '{dim}'."
                )
            if da.sizes[dim] != size:
                raise ValueError(
                    f"Variable '{var_name}' dimension '{dim}' has size {da.sizes[dim]}, expected {size}."
                )
            # Rows and columns are written in array order, which must be the
            # grid's: south to north and west to east, as open_dataset returns.
            if dim in da.coords and not (np.diff(da.coords[dim].values) > 0).all():
                raise ValueError(
                    f"Variable '{var_name}' coordinate '{dim}' must increase along "
                    f"the dimension, as the file's grid does; sort the Dataset "
                    f"first, e.g. ds.sortby('{dim}')."
                )

        if "time" not in da.dims:
            raise ValueError(
                f"Variable '{var_name}' data must include the 'time' dimension."
            )

        if "level" in da.dims:
            if "level" not in ds.coords:
                raise ValueError(
                    f"Variable '{var_name}' uses a 'level' dimension but the dataset has no shared level coordinate."
                )
            transposed = da.transpose("time", "level", *h_dims, missing_dims="raise")
            # Renumber upper-air levels 1..N in coordinate order.
            slots: list[tuple[int | None, int]] = [
                (slot, slot + 1) for slot in range(ds.sizes["level"])
            ]
        else:
            transposed = da.transpose("time", *h_dims, missing_dims="raise")
            slots = [(None, 0)]
        variables.append((var_name, transposed, slots))

    # After the per-variable checks, so a descending coordinate gets its own message.
    _check_grid_coords(ds, grid)

    # First pass: a (variable, level) that holds data at any time step is a
    # slot at every time step. Each slice is read and checked here, so a
    # partly-NaN slice raises before the output file is opened.
    occupied: dict[str, list[tuple[int | None, int]]] = {}
    for var_name, transposed, slots in variables:
        has_data = [False] * len(slots)
        for time_index, time in enumerate(times):
            for i, (slot, level_index) in enumerate(slots):
                data = _read_slice(transposed, time_index, slot)
                nan_mask = np.isnan(data)
                if nan_mask.all():
                    continue
                if nan_mask.any():
                    raise ValueError(
                        f"Variable '{var_name}' contains missing values at time {pd.Timestamp(time)} "
                        f"level {level_index}; write_dataset() requires each slice to be "
                        "complete or entirely NaN."
                    )
                if not np.isfinite(data).all():
                    raise ValueError(
                        f"{var_name} at level {level_index} has infinite values; ARL packs "
                        "finite values only."
                    )
                has_data[i] = True
        occupied[var_name] = [
            slot for slot, keep in zip(slots, has_data, strict=True) if keep
        ]

    # Every time step has the same records, so one index record size fits all.
    # Checked before the file is opened and the first time step is packed.
    entries = [0] * len(resolved_vertical_axis.levels)
    for var_name, slots in occupied.items():
        for _, level_index in slots:
            entries[level_index] += 2 if var_name in diff_names else 1
    _check_index_fits(
        _index_bytes(entries),
        record_length_from_grid(grid),
        nx=grid.nx,
        ny=grid.ny,
    )

    with (
        summarize_uniform_fields(stacklevel=2),
        atomic_output(filename_or_obj) as tmp_path,
        File(
            tmp_path,
            mode="w",
            source=source,
            grid=grid,
            vertical_axis=resolved_vertical_axis,
        ) as arl,
    ):
        for time_index, time in enumerate(times):
            recordset = arl.create_recordset(
                pd.Timestamp(time),
                forecast=forecast_hours[time_index],
            )

            for var_name, transposed, _slots in variables:
                for slot, level_index in occupied[var_name]:
                    # An all-NaN slice in an occupied slot is written as a
                    # record flagged missing (forecast hour -1, as pakini.f).
                    recordset.create_datarecord(
                        variable=var_name,
                        level=int(level_index),
                        forecast=forecast_hours[time_index],
                        data=_read_slice(transposed, time_index, slot),
                        diff=diff_names.get(var_name),
                    )

            # Write each time step as soon as it is filled so peak memory is
            # one time step, not the whole file.
            arl.flush()

    return Path(filename_or_obj)
