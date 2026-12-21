"""Helpers shared by test modules."""

import functools
import warnings

import numpy as np
import pandas as pd

from arlmet import ARLFormatWarning, File
from arlmet._grid import Grid, Projection
from arlmet.vertical import PressureAxis, VerticalAxis

NX = NY = 20


def make_test_grid(nx: int = 20, ny: int = 20, **overrides) -> Grid:
    """
    Return a small lat/lon grid; keyword *overrides* replace Projection fields.

    The default is 20 by 20 cells of 1 degree, synced at (-10 N, 20 E).
    """
    params = dict(
        pole_lat=90.0,
        pole_lon=0.0,
        tangent_lat=1.0,
        tangent_lon=1.0,
        grid_size=0.0,
        orientation=0.0,
        cone_angle=0.0,
        sync_x=1.0,
        sync_y=1.0,
        sync_lat=-10.0,
        sync_lon=20.0,
    )
    params.update(overrides)
    return Grid(projection=Projection(**params), nx=nx, ny=ny)


def writes_small_uniform_fields(func):
    """
    Let a fixture write uniform fields below the packing precision.

    The tests read those fields back as the packed file holds them, so the
    writer's warning is not what they are about.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ARLFormatWarning)
            return func(*args, **kwargs)

    return wrapper


def field(time_index: int, offset: float, nx: int = NX, ny: int = NY) -> np.ndarray:
    """Return a ramp field: the cell number plus *offset* plus 10 per time step."""
    base = np.arange(nx * ny, dtype=np.float32).reshape(ny, nx)
    return base + offset + 10.0 * time_index


def write_simple_file(
    path,
    times,
    *,
    grid: Grid | None = None,
    vertical_axis: VerticalAxis | None = None,
    source: str = "TEST",
    forecast: int = 0,
):
    """
    Write *times* as time steps of PRSS at level 0 and TEMP at level 1.

    Each time step is an index record, PRSS and TEMP, on a
    ``PressureAxis([0, 1000])`` unless *vertical_axis* says otherwise.
    """
    grid = grid or make_test_grid()
    vertical_axis = vertical_axis or PressureAxis(levels=[0.0, 1000.0])
    with File(
        path, mode="w", source=source, grid=grid, vertical_axis=vertical_axis
    ) as arl:
        for i, time in enumerate(times):
            rs = arl.create_recordset(pd.Timestamp(time), forecast=forecast)
            for name, level, offset in (("PRSS", 0, 1000.0), ("TEMP", 1, 280.0)):
                data = field(i, offset, grid.nx, grid.ny)
                rs.create_datarecord(name, level=level, forecast=forecast, data=data)
    return path


@writes_small_uniform_fields
def write_columns(
    path, axis, fields, times, *, grid: Grid | None = None, source="TEST"
):
    """
    Write fields that are the same at every grid point.

    *fields* maps ``(name, level)`` to a value, or to one value per time when
    *times* is a list. *times* is a time or a list of times.
    """
    grid = grid or make_test_grid()
    times = [times] if isinstance(times, str | pd.Timestamp) else list(times)
    with File(path, mode="w", source=source, grid=grid, vertical_axis=axis) as arl:
        for i, time in enumerate(times):
            rs = arl.create_recordset(pd.Timestamp(time), forecast=0)
            for (name, level), value in fields.items():
                value = np.broadcast_to(value, len(times))[i]
                data = np.full((grid.ny, grid.nx), value, dtype=np.float32)
                rs.create_datarecord(name, level=level, forecast=0, data=data)
    return path
