"""Helpers shared by test modules."""

import functools
import warnings

from arlmet import ARLFormatWarning
from arlmet._grid import Grid, Projection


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
