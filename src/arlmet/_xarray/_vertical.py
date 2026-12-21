"""xarray-aware vertical coordinate helpers for ARL datasets."""

from __future__ import annotations

import numpy as np
import xarray as xr

from arlmet._ops.sample.column import column_for
from arlmet._ops.sample.horizontal import nodes_plan
from arlmet.vertical import (
    _ZMDL_MIN,
    HybridAxis,
    PressureAxis,
    SigmaAxis,
    TerrainAxis,
    WrfAxis,
    _terrain_following_z_agl,
    _zmdlt,
)

from ._sampling import DatasetMet

__all__ = ["pressure", "z_agl", "z_msl"]


def _column(ds: xr.Dataset, name: str, attrs: dict[str, str]) -> xr.DataArray:
    """
    *name* (``pressure`` or ``z_agl``) of each level at each grid point, from :func:`arlmet.sample_points`' column.

    The Dataset is read as the file :func:`arlmet.write_dataset` would write
    from it, so its levels are that file's levels 1 to N.
    """
    met = DatasetMet(ds)
    ny, nx = met.grid.ny, met.grid.nx
    ys, xs = np.divmod(np.arange(ny * nx), nx)
    every_node = nodes_plan(
        met.grid.full_window(), np.ones(ny * nx, dtype=bool), xs, ys
    )
    values = []
    for time in met.times:
        column = column_for(met[time], every_node, z_kind="pressure", levels=None)
        assert column is not None
        values.append(getattr(column, name)[:, 1:].reshape(ny, nx, -1))
    dims = ("time", "level", *met.grid.dims)
    return xr.DataArray(
        np.moveaxis(np.stack(values), -1, 1).astype(np.float32),
        dims=dims,
        coords={k: c for k, c in ds.coords.items() if set(c.dims) <= set(dims)},
        attrs=attrs,
    )


def pressure(ds: xr.Dataset) -> xr.DataArray:
    """
    Pressure (hPa) at each level.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from :func:`arlmet.open_dataset`. On sigma, hybrid and WRF
        files the values come from the column :func:`arlmet.sample_points`
        builds, which reads the Dataset's whole grid: crop it with
        ``open_dataset(bbox=...)``, not ``sel``.

    Returns
    -------
    xr.DataArray
        - **flag=2**: the stored 1D ``pressure`` non-dim coord ``(level,)``.
        - **flag=1** (sigma): the ``PRES`` data variable when the dataset has
          it, as HYSPLIT's ``prfsig`` uses it; otherwise, as for flag 4, a
          spatially varying array ``(time, level, y, x)`` computed from surface
          pressure (``PRSS``) via sigma-to-pressure conversion.
        - **flag=4** (hybrid): computed from ``PRSS`` and the stored levels;
          ``PRES`` is not used, as in HYSPLIT's ``prfecm``.
        - **flag=3**: returns the ``PRES`` data variable (3D pressure field in
          hPa) if present in the dataset. Terrain-following ARL files typically
          store this field. Raises ``ValueError`` if ``PRES`` is absent.
        - **flag=5** (WRF): returns the ``PRES`` data variable, as HYSPLIT's
          ``prfwrf`` does; WRF's hybrid levels need coefficients the file does
          not store. Raises ``ValueError`` if ``PRES`` is absent.
    """
    vaxis = ds.arl.vertical_axis

    if isinstance(vaxis, PressureAxis):
        if "pressure" not in ds.coords:
            raise ValueError("Dataset has no 'pressure' coordinate.")
        return ds.coords["pressure"]

    if vaxis._pres != "never" and "PRES" in ds:
        return ds["PRES"]
    if vaxis._pres == "required":
        raise ValueError(
            f"pressure() for {vaxis.coord_system} (flag={vaxis.flag}) files "
            "requires a 'PRES' (3D pressure) variable in the dataset."
        )
    return _column(
        ds,
        "pressure",
        {"units": "hPa", "long_name": "air pressure", "standard_name": "air_pressure"},
    )


def z_agl(ds: xr.Dataset) -> xr.DataArray:
    """
    Height above ground level (m) at each level.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from :func:`arlmet.open_dataset`. On sigma, hybrid and WRF
        files the values come from the column :func:`arlmet.sample_points`
        builds, which reads the Dataset's whole grid: crop it with
        ``open_dataset(bbox=...)``, not ``sel``. A Dataset cut in ``level``
        is read as a file with only those levels, so on sigma, hybrid and WRF
        files its column starts at the first of them and the heights differ
        from the full Dataset's.

    Returns
    -------
    xr.DataArray
        - **flag=2**: ``HGTS - SHGT`` (geopotential height minus terrain).
          Requires ``HGTS`` and ``SHGT`` in the dataset.
        - **flag=1/4**: hypsometric integration from the ground through
          :func:`pressure` with the virtual temperature, as HYSPLIT's
          ``prfsig`` and ``prfecm`` do: the ground is at ``PRSS`` and ``T02M``
          (else ``TMPS``, else the first level's ``TEMP`` brought down
          adiabatically), and the virtual temperature is ``TEMP (1 + 0.61 q)``
          with ``q`` from ``SPHU``, else ``RELH``, else 0. Requires ``PRSS``
          and ``TEMP`` (or ``THET`` and ``PRES``).
        - **flag=3**: ``Z* (1 - SHGT / 20000)`` from the stored ``height``
          coordinate ``Z*``, as HYSPLIT's ``prfter`` and
          :func:`arlmet.sample_points` put the levels (``ZMDL``, 25000 m at
          ``sample_points``' default ``model_top``, in place of 20000 on a
          file whose source is ``RAMS``). Requires ``SHGT``.
        - **flag=5** (WRF): as flag 1 with ``PRES``, as HYSPLIT's ``prfsig``
          does for a WRF file without WRF's hybrid coefficients; the ground
          temperature without ``T02M`` is the first level's brought down
          adiabatically from its eta. Requires ``PRSS``, ``PRES`` and ``TEMP``
          (or ``THET``, from which ``TEMP`` is ``THET * (PRES / 1000) ** 0.286``,
          as :func:`arlmet.sample_points` reads a file without ``TEMP``).
    """
    vaxis = ds.arl.vertical_axis

    if isinstance(vaxis, PressureAxis):
        for name in ("HGTS", "SHGT"):
            if name not in ds:
                raise ValueError(
                    f"z_agl() for pressure-level (flag=2) files requires '{name}' in dataset."
                )
        return ds["HGTS"] - ds["SHGT"]

    if isinstance(vaxis, (SigmaAxis, HybridAxis, WrfAxis)):
        return _column(
            ds,
            "z_agl",
            {
                "units": "m",
                "long_name": "height above ground level",
                "standard_name": "height",
            },
        )

    if isinstance(vaxis, TerrainAxis):
        if "height" not in ds.coords or "SHGT" not in ds:
            raise ValueError(
                "z_agl() for terrain-following (flag=3) files requires the 'height' "
                "coordinate and 'SHGT' in dataset."
            )
        # A RAMS file's ZMDLT is ZMDL: 25000 m at sample_points' default model_top.
        zmdlt = _zmdlt(ds.attrs.get("source"), _ZMDL_MIN)
        shgt = ds["SHGT"]
        z = _terrain_following_z_agl(ds.coords["height"], shgt, zmdlt)
        z = z.transpose(*shgt.dims[: -len(ds.arl.grid.dims)], "level", ...)
        z.attrs = {
            "units": "m",
            "long_name": "height above ground level",
            "standard_name": "height",
        }
        return z

    raise NotImplementedError(f"z_agl() is not supported for {type(vaxis).__name__}.")


def z_msl(ds: xr.Dataset) -> xr.DataArray:
    """
    Height above mean sea level (m) at each level.

    Requires ``SHGT`` (surface terrain height in meters) in the dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from :func:`arlmet.open_dataset`.

    Returns
    -------
    xr.DataArray
        ``z_agl(ds) + ds["SHGT"]``.
    """
    if "SHGT" not in ds:
        raise ValueError(
            "z_msl() requires 'SHGT' (terrain height in meters) in dataset."
        )
    try:
        agl = z_agl(ds)
    except ValueError as err:
        raise ValueError(
            f"z_msl() adds SHGT to the heights above ground: {err}"
        ) from err
    result = agl + ds["SHGT"]
    result.attrs = {"units": "m", "long_name": "height above mean sea level"}
    return result
