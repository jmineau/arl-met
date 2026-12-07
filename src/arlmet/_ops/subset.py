"""Subset extraction helpers for ARL meteorology files."""

from __future__ import annotations

import operator
import os
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from arlmet._exceptions import ARLFormatError, ARLFormatWarning, _UniformFieldWarning
from arlmet._file import File, open_file
from arlmet._grid import Grid, GridWindow
from arlmet._header import Header, record_length_from_grid, split_grid_component
from arlmet._indexrecord import IndexRecord, LvlInfo, VarInfo, _derive_index_forecast
from arlmet._io import atomic_output, reject_same_file
from arlmet.packing import calculate_checksum
from arlmet.record import DataRecord, _checked_header
from arlmet.vertical import VerticalAxis

if TYPE_CHECKING:
    from arlmet._recordset import RecordSet

__all__ = ["extract_subset"]


def check_levels(levels: Iterable[int]) -> tuple[int, ...]:
    """
    Return sorted unique level indices: integers only, at least one.

    This is the part of the rule that needs no file; a string or a float is a
    mistake, not a level.
    """
    if isinstance(levels, (str, bytes)):
        raise TypeError(f"levels must be integer level indices, not {levels!r}.")
    try:
        # operator.index takes integers (NumPy's too) and refuses 1.5 or "1".
        normalized = tuple(sorted({operator.index(level) for level in levels}))
    except TypeError:
        raise TypeError(
            f"levels must be integer level indices, got {list(levels)!r}."
        ) from None
    if not normalized:
        raise ValueError("levels must include at least one level index.")
    return normalized


def require_surface(levels: Sequence[int]) -> None:
    """
    Raise unless the sorted ``levels`` include 0, which an output is renumbered from.
    """
    if 0 not in levels:
        raise ValueError(
            "levels must include 0, the surface: the output is renumbered from "
            "zero, and level 0 of an ARL file holds the surface fields, so "
            f"leaving it out would turn level {levels[0]} into the "
            "surface. Add 0 to levels (variables= limits what is written)."
        )


def check_bbox(bbox: tuple[float, float, float, float]) -> None:
    """
    Raise for a bbox whose latitudes cannot be on the Earth, before any file is read.

    Whether it meets a grid is known only once a file is open.
    """
    _, south, _, north = bbox
    if not -90 <= south <= north <= 90:
        raise ValueError(
            f"bbox {tuple(bbox)}: latitudes must lie in -90 to 90 with south <= north. "
            "A bbox is (west, south, east, north) in degrees."
        )


def normalize_levels(
    vertical_axis: VerticalAxis, levels: Iterable[int] | None
) -> tuple[int, ...]:
    """
    Normalize a level selection to sorted unique ARL level indices.
    """
    if levels is None:
        return tuple(range(len(vertical_axis.levels)))

    normalized = check_levels(levels)
    max_index = len(vertical_axis.levels) - 1
    if normalized[0] < 0 or normalized[-1] > max_index:
        raise ValueError(f"levels must be between 0 and {max_index}, got {normalized}.")
    return normalized


def resolve_window(
    file: File, bbox: tuple[float, float, float, float] | None, bbox_crs: Any = None
) -> GridWindow:
    """
    Resolve a bbox selection to a grid window.
    """
    if bbox is None:
        if bbox_crs is not None:
            raise ValueError("bbox_crs is given without a bbox.")
        return file.grid.full_window()
    return file.grid.window_from_bbox(bbox, bbox_crs=bbox_crs)


def select_records(
    records: Sequence[DataRecord],
    *,
    levels: set[int] | None = None,
    variables: set[str] | None = None,
) -> list[DataRecord]:
    """
    Filter records by ARL level index and variable name.
    """
    return [
        record
        for record in records
        if (levels is None or record.level in levels)
        and (variables is None or record.variable in variables)
    ]


def validate_variables(variables: set[str], recordsets: Sequence[RecordSet]) -> None:
    """
    Fail when a requested variable is not in the file, or none was requested.

    A name the file does not hold would otherwise be dropped without a word,
    and a selection of only such names would write an empty file.
    """
    if not variables:
        raise ValueError("variables must include at least one variable name.")

    # A DIF record hangs off the record it corrects and is not in ``records``.
    in_file = {
        r.variable
        for recordset in recordsets
        for record in recordset.records
        for r in (record, *record.diffs)
    }
    unknown = sorted(variables - in_file)
    if unknown:
        raise ValueError(
            f"variables not in the file: {', '.join(unknown)}. "
            f"The file holds: {', '.join(sorted(in_file))}."
        )


def _source_index_entries(
    selected_records: Sequence[DataRecord], level_map: dict[int, int]
) -> list[tuple[int, str, VarInfo]]:
    """
    Index manifest entries ``(output level, name, info)`` for selected records.

    Each record is followed by its DIF records, if any, as in the output file.
    Checksums and reserved flags come from the source index; they size the
    output index record for validation.
    """
    entries = []
    for record in selected_records:
        level = level_map[record.level]
        for rec in (record, *record.diffs):
            entries.append(
                (
                    level,
                    rec.variable,
                    VarInfo(checksum=rec.checksum, reserved=(rec._reserved or "")[:1]),
                )
            )
    return entries


def _build_subset_index_record(
    recordset: RecordSet,
    *,
    subset_grid: Grid,
    subset_axis: VerticalAxis,
    selected_records: Sequence[DataRecord],
    entries: Iterable[tuple[int, str, VarInfo]],
) -> IndexRecord:
    """
    Build the output index record for one subsetted time step.

    ``entries`` lists ``(output level, variable name, VarInfo)`` in file order.
    """
    forecast = _derive_index_forecast(
        (record.forecast for record in selected_records),
        recordset.forecast,
    )

    level_records: dict[int, list[tuple[str, VarInfo]]] = {
        level: [] for level in range(len(subset_axis.levels))
    }
    for level, name, info in entries:
        level_records[level].append((name, info))

    grid_x = split_grid_component(subset_grid.nx)[0]
    grid_y = split_grid_component(subset_grid.ny)[0]
    levels = [
        LvlInfo(
            level=level,
            height=float(height),
            variables=level_records[level],
        )
        for level, height in enumerate(subset_axis.levels)
    ]
    projection = subset_grid.projection
    time = recordset.time
    return IndexRecord(
        header=Header(
            year=time.year,
            month=time.month,
            day=time.day,
            hour=time.hour,
            forecast=forecast,
            level=0,
            grid=(grid_x, grid_y),
            variable="INDX",
            exponent=0,
            precision=0.0,
            initial_value=0.0,
        ),
        source=recordset.source,
        forecast=forecast,
        minutes=time.minute,
        pole_lat=projection.pole_lat,
        pole_lon=projection.pole_lon,
        tangent_lat=projection.tangent_lat,
        tangent_lon=projection.tangent_lon,
        grid_size=projection.grid_size,
        orientation=projection.orientation,
        cone_angle=projection.cone_angle,
        sync_x=projection.sync_x,
        sync_y=projection.sync_y,
        sync_lat=projection.sync_lat,
        sync_lon=projection.sync_lon,
        reserved=subset_axis.offset,
        nx=subset_grid.nx,
        ny=subset_grid.ny,
        nz=len(levels),
        vertical_flag=subset_axis.flag,
        levels=levels,
    )


def validate_subset_record_length(
    selected_recordsets: Sequence[tuple[RecordSet, Sequence[DataRecord]]],
    *,
    subset_grid: Grid,
    subset_axis: VerticalAxis,
    level_map: dict[int, int],
) -> None:
    """
    Fail early when a cropped ARL grid cannot fit its index record.
    """
    record_len = record_length_from_grid(grid=subset_grid)
    for recordset, selected_records in selected_recordsets:
        index = _build_subset_index_record(
            recordset,
            subset_grid=subset_grid,
            subset_axis=subset_axis,
            selected_records=selected_records,
            entries=_source_index_entries(selected_records, level_map),
        )
        index.to_record_bytes(record_len)


# Byte offsets of the level field in a record header (see Header.FIELDS).
_LEVEL_START, _LEVEL_STOP = Header.FIELDS["level"][:2]


def _copy_subset_records(
    src: File,
    out: BinaryIO,
    selected_recordsets: Sequence[tuple[RecordSet, Sequence[DataRecord]]],
    *,
    subset_grid: Grid,
    subset_axis: VerticalAxis,
    level_map: dict[int, int],
) -> None:
    """
    Write an uncropped subset by copying record bytes instead of re-packing.

    Without a horizontal crop a record's packed bytes do not depend on which
    other records are kept, so each selected record, followed by its DIF
    records, is copied verbatim with only the header's level field
    renumbered. Only the index records are rebuilt, with checksums recomputed
    from the copied bytes and blank reserved flags, as a re-pack writes them.

    The output decodes to exactly the source values. For records that
    re-packing reproduces byte for byte (those written by arlmet without a
    DIF record) it is identical to the re-pack path's output; otherwise the
    re-pack path re-quantizes the values and this path is the more faithful.

    Each time step's index record is written last, over a placeholder, once
    the checksums of its records are known, so memory stays at a few records.
    """
    record_length = src.record_length
    src_fh = src.handle
    placeholder = bytes(record_length)

    for recordset, selected_records in selected_recordsets:
        index_position = out.tell()
        out.write(placeholder)

        entries: list[tuple[int, str, VarInfo]] = []
        for record in selected_records:
            level = level_map[record.level]
            level_field = f"{level:2d}".encode("ascii")
            for rec in (record, *record.diffs):
                src_fh.seek(rec.position)
                raw = src_fh.read(record_length)
                if len(raw) != record_length:
                    raise ARLFormatError(
                        f"{src.path}: record {rec.variable!r} at byte "
                        f"{rec.position} is truncated."
                    )
                # As the reader checks it: a header named NULL marks the record missing.
                _checked_header(rec, raw)
                # Write the record with its level renumbered, without copying it.
                view = memoryview(raw)
                out.write(view[:_LEVEL_START])
                out.write(level_field)
                out.write(view[_LEVEL_STOP:])
                checksum = calculate_checksum(view[Header.N_BYTES :])
                entries.append((level, rec.variable, VarInfo(checksum, reserved="")))

        index = _build_subset_index_record(
            recordset,
            subset_grid=subset_grid,
            subset_axis=subset_axis,
            selected_records=selected_records,
            entries=entries,
        )
        out.seek(index_position)
        out.write(index.to_record_bytes(record_length))
        out.seek(0, os.SEEK_END)


def _repack_subset_records(
    src: File,
    dest: Path,
    selected_recordsets: Sequence[tuple[RecordSet, Sequence[DataRecord]]],
    *,
    window: GridWindow,
    subset_grid: Grid,
    subset_axis: VerticalAxis,
    level_map: dict[int, int],
) -> None:
    """
    Write a cropped subset by unpacking each record's window and re-packing it.

    A uniform field below the packing precision, which the source file already
    holds, warns once for the whole file, not once per record.
    """
    with (
        warnings.catch_warnings(record=True) as caught,
        File(
            dest,
            mode="w",
            source=src.source,
            grid=subset_grid,
            vertical_axis=subset_axis,
        ) as out,
    ):
        warnings.simplefilter("always")
        for src_recordset, selected_records in selected_recordsets:
            dst_recordset = out.create_recordset(
                src_recordset.time,
                forecast=src_recordset.forecast,
            )
            for record in selected_records:
                # record.read() returns the full-precision value (the parent
                # plus its DIF records); create_datarecord(diff=...) relies on
                # this to work the DIF records out again against the newly
                # packed parent, keeping their names and number.
                data = record.read(window=window)
                dst_recordset.create_datarecord(
                    variable=record.variable,
                    level=level_map[record.level],
                    forecast=record.forecast,
                    data=data,
                    diff=[diff.variable for diff in record.diffs],
                )
            # Write each time step as soon as it is filled so peak memory
            # is one time step, not the whole output.
            out.flush()

    levels_by_variable: dict[str, set[int]] = {}
    for w in caught:
        if isinstance(w.message, _UniformFieldWarning):
            levels_by_variable.setdefault(w.message.variable, set()).add(
                w.message.level
            )
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if levels_by_variable:
        fields = "; ".join(
            f"{name} at levels {', '.join(map(str, sorted(levels)))}"
            for name, levels in sorted(levels_by_variable.items())
        )
        warnings.warn(
            "Uniform fields below ARL's packing precision read back as zero past "
            f"the first column in the crop, as in xtrct_grid's: {fields}.",
            ARLFormatWarning,
            stacklevel=3,
        )


def _is_full_window(grid: Grid, window: GridWindow) -> bool:
    """Return True when ``window`` covers all of ``grid`` (no horizontal crop)."""
    return window == grid.full_window()


def extract_subset(
    path: File | str | os.PathLike[str],
    dest: str | os.PathLike[str],
    *,
    bbox: tuple[float, float, float, float] | None = None,
    bbox_crs: Any = None,
    levels: Iterable[int] | None = None,
    variables: str | Iterable[str] | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Extract a spatial/vertical subset from an ARL file into a new ARL file.

    Parameters
    ----------
    path : path-like or File
        Input ARL file: a path, which is opened and closed here, or an open
        :class:`~arlmet.File`, which is left open for the caller.
    dest : path-like
        Output ARL file. Must not be the input file.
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
        Integer ARL level indices to keep, which must include 0, the surface.
        Output levels are compacted and renumbered from zero while preserving
        the selected level heights.
    variables : str or iterable of str, optional
        Variable names to keep, as the file spells them (``"TEMP"``, not
        ``"temp"``); a single string is one name. A ``DIF*`` name the file
        holds is accepted, but naming it selects nothing: a ``DIF*`` record is
        written with its parent record, when the parent is selected. All
        variables are included by default.
    overwrite : bool, default False
        Replace an existing ``dest``. By default an existing ``dest`` is
        returned as it is, without reading the input, so a rerun skips
        finished work; nothing checks that it came from the same inputs and
        arguments.

    Returns
    -------
    pathlib.Path
        The output path, ``Path(dest)``. Open it with :class:`~arlmet.File`
        or :func:`~arlmet.open_dataset` to read the subset.

    Raises
    ------
    TypeError
        If ``levels`` holds anything but integers (a string, or 1.5).
    ValueError
        If ``dest`` is the same file as the input, the cropped grid is too
        small to hold the ARL index record, ``levels`` leaves out level 0 (the
        surface: the output is renumbered from zero, so the lowest kept level
        would become the surface), ``variables`` is
        empty or names a variable the file does not hold (every unknown name
        is listed, also when others are known), or the selected levels and
        variables leave no record in any time step, so there is nothing to
        write.

    Notes
    -----
    The subset is written to a temporary file next to ``dest`` and renamed
    into place once complete, so an interrupted run never leaves a truncated
    file under the final name.

    Without a horizontal crop (``bbox`` is None or covers the whole grid),
    the selected records are copied byte for byte, with only their level
    numbers and the index records rewritten, which is much faster than
    unpacking and re-packing them. A crop re-packs each record's window.
    Either way each ``DIF*`` record is written right after the record it
    corrects, and the index record lists the records in that order.

    A crop packs a uniform field smaller than ARL's packing precision as
    ``xtrct_grid`` does, so it reads back as zero past the first column, even
    when the source stored it finer. One :class:`~arlmet.ARLFormatWarning`
    lists those fields for the whole file.

    Examples
    --------
    >>> import arlmet
    >>> out = arlmet.extract_subset(
    ...     "met.arl",
    ...     "subset.arl",
    ...     bbox=(-114.0, 39.0, -110.0, 42.0),
    ...     levels=[0, 1, 2],
    ... )
    >>> ds = arlmet.open_dataset(out)
    """
    reject_same_file(path.path if isinstance(path, File) else path, dest)
    if not overwrite and Path(dest).is_file():
        return Path(dest)
    if isinstance(variables, str):
        variables = [variables]  # one name, not its letters
    variable_names = None if variables is None else set(variables)

    with open_file(path) as src:
        window = resolve_window(src, bbox, bbox_crs)
        selected_levels = normalize_levels(src.vertical_axis, levels)
        require_surface(selected_levels)
        selected_level_set = set(selected_levels)
        level_map = {
            old_level: new_level for new_level, old_level in enumerate(selected_levels)
        }

        subset_grid = src.grid.subset(window)
        subset_axis = VerticalAxis.from_flag(
            src.vertical_axis.flag,
            levels=src.vertical_axis.levels[list(selected_levels)].tolist(),
            offset=src.vertical_axis.offset,
        )
        source_recordsets = [src[time] for time in src.times]
        if variable_names is not None:
            validate_variables(variable_names, source_recordsets)
        selected_recordsets = []
        for src_recordset in source_recordsets:
            selected_records = select_records(
                src_recordset.records,
                levels=selected_level_set,
                variables=variable_names,
            )
            if selected_records:
                selected_recordsets.append((src_recordset, selected_records))
        if not selected_recordsets:
            raise ValueError(
                "The selected levels and variables leave no record in the file, "
                "so there is nothing to write."
            )

        validate_subset_record_length(
            selected_recordsets,
            subset_grid=subset_grid,
            subset_axis=subset_axis,
            level_map=level_map,
        )

        # Write to a temporary file that replaces dest only once
        # complete, so an interrupted run never leaves a truncated output.
        with atomic_output(dest) as tmp_path:
            if _is_full_window(src.grid, window):
                with open(tmp_path, "wb") as out:
                    _copy_subset_records(
                        src,
                        out,
                        selected_recordsets,
                        subset_grid=subset_grid,
                        subset_axis=subset_axis,
                        level_map=level_map,
                    )
            else:
                _repack_subset_records(
                    src,
                    tmp_path,
                    selected_recordsets,
                    window=window,
                    subset_grid=subset_grid,
                    subset_axis=subset_axis,
                    level_map=level_map,
                )

    return Path(dest)
