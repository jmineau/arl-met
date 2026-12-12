"""xarray accessor for ARL-specific dataset metadata."""

from __future__ import annotations

import xarray as xr

from arlmet._grid import Grid
from arlmet.vertical import VerticalAxis

from ._coords import (
    _check_level_is_a_dimension,
    _physical_level_coord,
    grid_from_coord,
    vaxis_from_coord,
)

__all__ = ["ARLDatasetAccessor"]


@xr.register_dataset_accessor("arl")
class ARLDatasetAccessor:
    """
    xarray accessor exposing ARL-specific metadata on a Dataset.

    Access via ``ds.arl`` on a Dataset from :func:`~arlmet.open_dataset` (the accessor
    registers when ``arlmet`` is imported). It rebuilds the grid, the vertical
    axis and the source from the Dataset's coordinates and attrs.

    Examples
    --------
    >>> import arlmet
    >>> ds = arlmet.open_dataset("met.arl")
    >>> ds.arl.source
    'DOCS'
    """

    def __init__(self, xarray_obj: xr.Dataset):
        self._obj = xarray_obj

    @property
    def grid(self) -> Grid:
        """
        Horizontal grid and projection of the Dataset.

        Rebuilt from the attrs of the ``arl_grid`` coordinate.

        Returns
        -------
        Grid
            The grid the file was written on.

        Raises
        ------
        AttributeError
            If the Dataset has no ``arl_grid`` coordinate, because it was not
            opened with :func:`~arlmet.open_dataset`.

        See Also
        --------
        ARLDatasetAccessor.vertical_axis : The vertical coordinate.
        arlmet.Grid : The horizontal grid and its methods.

        Examples
        --------
        >>> import arlmet
        >>> ds = arlmet.open_dataset("met.arl")
        >>> ds.arl.grid
        Grid(latlon, 61×51)
        """
        if "arl_grid" not in self._obj.coords:
            raise AttributeError(
                "Dataset has no 'arl_grid' coordinate. Open files with arlmet.open_dataset()."
            )
        return grid_from_coord(self._obj.coords["arl_grid"])

    @property
    def vertical_axis(self) -> VerticalAxis | None:
        """
        Vertical coordinate of the Dataset.

        Rebuilt from the ``vertical_flag`` attr and the ``level`` coordinate's
        attrs, as the :class:`~arlmet.VerticalAxis` subclass of the file's vertical flag.

        Returns
        -------
        VerticalAxis or None
            ``None`` when the Dataset has no ``level`` dimension (a
            surface-only Dataset).

        See Also
        --------
        ARLDatasetAccessor.grid : The horizontal grid.
        arlmet.VerticalAxis : The vertical axis and its subclasses.
        arlmet.pressure : Pressure of each level.
        arlmet.z_agl : Height above ground of each level.

        Examples
        --------
        >>> import arlmet
        >>> ds = arlmet.open_dataset("met.arl")
        >>> ds.arl.vertical_axis
        PressureAxis(n=5)
        """
        # Dataset case: integer 'level' coord + physical non-dim coord with "surface" attr
        flag = self._obj.attrs.get("vertical_flag")
        if flag is None or "level" not in self._obj.coords:
            return None
        _check_level_is_a_dimension(self._obj)
        coord = _physical_level_coord(self._obj)
        if coord is None:
            return None
        return vaxis_from_coord(int(flag), self._obj.coords["level"], coord)

    @property
    def source(self) -> str:
        """
        ARL source identifier of the Dataset.

        Returns
        -------
        str
            The 4-character source ID in ``ds.attrs["source"]``, or ``""``
            when the attr is missing.

        See Also
        --------
        arlmet.File.source : The same ID on an open file.

        Examples
        --------
        >>> import arlmet
        >>> ds = arlmet.open_dataset("met.arl")
        >>> ds.arl.source
        'DOCS'
        """
        return str(self._obj.attrs.get("source", ""))
