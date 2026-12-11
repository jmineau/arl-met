Quick Start
===========

This page shows the shortest useful workflow: open an ARL file, inspect a few
variables, crop it to a smaller domain, write it back to disk, and sample it at
a point.

The examples run when the docs are built, on ``met.arl``, a small file of made-up
values that the build writes with :func:`arlmet.write_dataset`: a July day over
Utah, four time steps six hours apart, on a 61 by 51 grid of 0.1 degree cells
and four pressure levels. Use your own file's name in its place; if you have no
ARL file yet, :doc:`/guides/downloading` shows how to fetch one.

.. ipython:: python
   :suppress:

   import os

   import docs_examples

   docs_cwd = docs_examples.temp_workdir()
   docs_examples.sample_file("met.arl")

Open a file lazily with xarray
------------------------------

The main entry point is :func:`arlmet.open_dataset`. It returns an
``xarray.Dataset`` backed by lazy ARL reads, so variables are unpacked only
when you actually access them.

Surface variables (e.g. ``PRSS``, ``SHGT``) have dimensions
``(time, lat, lon)`` and upper-air variables (e.g. ``UWND``, ``VWND``,
``TEMP``) have dimensions ``(time, level, lat, lon)``. On a projected grid,
such as HRRR's or NAM's, ``lat`` and ``lon`` are ``y`` and ``x`` (the
``lat`` and ``lon`` coordinates are then 2D). The ``level``
coordinate holds the level numbers 1 to N on every vertical type; on
pressure-level files the pressures are in the ``pressure`` coordinate. ``ds.isel(level=0)``
selects the first upper-air level for upper-air variables and leaves surface
variables unchanged.

.. ipython:: python

   import arlmet

   ds = arlmet.open_dataset("met.arl")
   print(ds)
   print(ds["PRSS"].dims)
   print(ds["UWND"].dims)
   ds.isel(level=0)  # selects first upper level; surface vars unchanged

arlmet also registers itself as an xarray backend, so the same Dataset is
available through :func:`xarray.open_dataset` with ``engine="arl"``. That route
adds xarray's generic options, such as ``chunks=`` for dask-backed arrays.
arl-met does not install dask: ``chunks=`` raises ``ImportError`` until you run
``pip install dask``.

.. ipython:: python

   import xarray as xr

   ds = xr.open_dataset("met.arl", engine="arl")
   ds = xr.open_dataset("met.arl", engine="arl", chunks={"time": 1})
   ds["TEMP"]

ARL files have no standard extension, so xarray recognizes them by their first
record: ``xr.open_dataset("met.arl")`` works without ``engine=`` too,
as long as no other installed backend claims the file first.

Crop to a smaller domain
------------------------

:func:`arlmet.extract_subset` writes a new ARL file holding only a box and the
levels you name, unpacking only the cells it keeps:

.. ipython:: python

   arlmet.extract_subset(
       "met.arl",
       "cropped.arl",
       bbox=(-114.0, 39.0, -110.0, 42.0),
       levels=[0, 1, 2],
   )

Pass the same ``bbox=`` and ``levels=`` to :func:`arlmet.open_dataset` to crop
while reading instead; :doc:`/guides/cropping` compares the two.

Modify a file and write it back
-------------------------------

:func:`arlmet.write_dataset` writes a Dataset laid out as
:func:`arlmet.open_dataset` returns it:

.. ipython:: python

   ds = arlmet.open_dataset("met.arl")
   ds["TEMP"] = ds["TEMP"] - 273.15
   arlmet.write_dataset(ds, "edited.arl")

:doc:`/guides/writing` covers ``DIF*`` records, forecast hours, and files the Dataset
writer cannot express.

Sample variables at arbitrary points
------------------------------------

Use :func:`arlmet.sample_points` for trajectory or receptor-style sampling.

.. ipython:: python

   import pandas as pd

   points = pd.DataFrame(
       {
           "lon": [-111.9],
           "lat": [40.7],
           "z": [850.0],
           "time": ["2024-07-18 00:00"],
       }
   )
   arlmet.sample_points("met.arl", points, ["UWND", "VWND"], z_kind="pressure")

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)

Where to go next
----------------

- :doc:`/tutorials/to-a-hysplit-run` to download, join and check the files for a HYSPLIT run
- :doc:`/guides/downloading` for NOAA archive download helpers
- :doc:`/guides/sampling` for heights, pressures and matching a HYSPLIT run
- :doc:`/reference/api` for the full reference
