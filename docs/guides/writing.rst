Reading and Writing Records
===========================

:func:`arlmet.open_dataset` reads a file as one xarray Dataset and
:func:`arlmet.write_dataset` writes one back; :class:`arlmet.File` reads and
writes the records themselves. arl-met has two supported authoring paths:

- :func:`arlmet.open_dataset` / :func:`arlmet.write_dataset` for the common
  case where surface variables have no ``level`` dimension and upper-air
  variables share one ``level`` coordinate.
- :class:`arlmet.File` for exact low-level control, including per-record
  forecast hours and other irregular layouts.

.. note::

   The documented Dataset writer is intentionally conservative. If you have a
   better idea for handling irregular ARL files at a higher level, open an
   issue or pull request. The current recommendation is to keep one simple
   Dataset contract and route edge cases through :class:`arlmet.File`.

The examples run when the docs are built, on ``met.arl``, a small file of made-up
values that the build writes with :func:`arlmet.write_dataset`
(:doc:`/getting_started/quickstart` describes it). Use your own file's name in its place.

.. ipython:: python
   :suppress:

   import os

   import docs_examples

   docs_cwd = docs_examples.temp_workdir()
   docs_examples.sample_file("met.arl")

Round-trip with Dataset
-----------------------

.. ipython:: python

   import arlmet

   ds = arlmet.open_dataset("met.arl")
   ds["TEMP"] = ds["TEMP"] - 273.15
   arlmet.write_dataset(ds, "edited.arl")
   arlmet.open_dataset("edited.arl")["TEMP"].max().item()  # degrees C now

``write_dataset()`` returns the output path and keeps an existing file; pass
``overwrite=True`` to replace it.

To request a trailing DIF record when writing a parent variable, set the
parent DataArray's ``diff`` attr to the DIF record name:

.. ipython:: python

   ds = arlmet.open_dataset("met.arl")
   ds["WWND"].attrs["diff"] = "DIFW"
   arlmet.write_dataset(ds, "edited-with-diff.arl")
   with arlmet.File("edited-with-diff.arl") as met:
       record = met[met.times[0]][(1, "WWND")]
       print([dif.variable for dif in record.diffs])

A file's ``DIF*`` records are added into their parents when it is opened, and
:func:`arlmet.open_dataset` sets each parent's ``diff`` attr to the record's
name, so a round trip writes them again without any setting by hand:

.. ipython:: python

   back = arlmet.open_dataset("edited-with-diff.arl")
   back["WWND"].attrs["diff"]
   arlmet.write_dataset(back, "round-trip.arl")
   with arlmet.File("round-trip.arl") as met:
       record = met[met.times[0]][(1, "WWND")]
       print([dif.variable for dif in record.diffs])

Dataset write contract
----------------------

- ``time`` and ``arl_grid`` must be present
- ``source`` must be in ``ds.attrs`` (``arlmet_version`` there is not written)
- ``forecast_hour(time)``, a coordinate, is the ARL index-record forecast hour
  (0 when absent)
- surface variables use dims ``(time, lat, lon)`` or ``(time, y, x)``
- upper-air variables use dims ``(time, level, lat, lon)`` or
  ``(time, level, y, x)``
- the ``lat`` and ``lon`` (or ``y`` and ``x``) coordinates increase along their
  dimensions, as :func:`arlmet.open_dataset` returns them; rows and columns are
  written in array order, so a Dataset turned north-up with
  ``ds.isel(lat=slice(None, None, -1))`` raises until it is sorted
  (``ds.sortby("lat")``)
- all upper-air variables must share the Dataset ``level`` coordinate

The ``forecast_hour`` coordinate holds one forecast hour per time step, the one
the ARL index record stores, and :func:`arlmet.write_dataset` writes it into the
index record and into every data record of that time step. A data record's own
forecast hour can differ from its index record's (an accumulated field taken from
a 6-hour forecast may say 6 where the index says 0); that is a fact about the
file's records, read with :attr:`arlmet.DataRecord.forecast`, and the Dataset
does not represent it. HYSPLIT reads a data record's forecast hour only as the
missing flag (a negative hour marks the record missing); the forecast hour it
uses is the index record's. So a round trip through a Dataset changes no value
HYSPLIT reads, and a file that must keep per-record hours is written with
:class:`arlmet.File` (below).

.. ipython:: python

   ds = arlmet.open_dataset("met.arl")
   ds["forecast_hour"]

A write also holds to these:

- ``forecast_hour`` must be a coordinate with dims ``("time",)`` when present
- variable names must be exactly 4 characters, as ARL stores them (a shorter
  name such as ``O3`` is refused rather than padded, since the padded name would
  not match the data variable when read back)
- each 2D slice must be finite, or entirely NaN, while a partly-NaN slice
  raises. A (variable, level) that holds data at some time step is written at
  every time step, and where its slice is entirely NaN (as a record flagged
  missing reads) the record is written flagged missing, as HYSPLIT's writer
  leaves a record it never fills (forecast hour -1); a (variable, level) that
  is NaN at every time step gets no record (this is how
  :func:`arlmet.open_dataset` represents a variable stored on only some
  levels). Finding which slices hold data takes one pass over the values
  before writing, so a lazy Dataset reads each slice twice
- upper-air levels are written in ``level`` coordinate order and renumbered
  ``1..N``, so a Dataset holding a subset of a file's levels (from
  ``open_dataset(levels=...)`` or ``ds.sel(level=...)``) is written as a
  compact file
- the output must not be the file the Dataset was opened from; write to a new
  path. The file is written to a temporary name and renamed into place when
  complete, so an interrupted write never leaves a truncated file
- generated DIF names must be declared on the parent variable with
  ``attrs["diff"]``, must start with ``DIF``, and must be one HYSPLIT's name
  table pairs with the parent (see below)
- Dataset DIF writing is parent-led; do not add ``DIF*`` variables as separate
  Dataset data variables
- surface-only datasets must pass ``vertical_axis=`` explicitly to
  :func:`arlmet.write_dataset`

Differential records
--------------------

arl-met supports two DIF authoring paths:

- low-level: pass ``diff="DIF..."`` to :meth:`arlmet.RecordSet.create_datarecord`
- Dataset: set ``DataArray.attrs["diff"] = "DIF..."`` on the parent variable

In both cases the caller supplies only the intended parent field values.
arl-met writes the parent record first, immediately unpacks the packed parent,
computes the residual ``target - unpacked_parent``, and writes that residual as
the trailing DIF record.

The low-level writer also takes several names, ``diff=["DIFW", "DIFW"]``, and
writes that many DIF records after the parent, in order. Each holds what
packing left after the parent and the DIF records before it, so a reader that
adds them all, as HYSPLIT and arl-met do, gets back to the target. This is how
a crop or rewrite keeps a parent's DIF records when a file has several; one is
the usual case, and the Dataset path writes one.

Validation rules:

- DIF names must start with ``DIF``
- each DIF name must be one that HYSPLIT's name table pairs with the parent at
  its level; any other pair raises ``ValueError`` (the table is under
  "Differential records" in :doc:`/reference/format`)
- generated DIF records inherit the parent time, level, and forecast
- the same DIF name cannot be rebound to a different parent variable during one
  write
- existing on-disk ``DIF*`` records are preserved on low-level rewrite and
  subset extraction

Reading records with File
-------------------------

A :class:`arlmet.File` holds a file's time steps in valid-time order.
Indexing it by a valid time gives that time step's :class:`arlmet.RecordSet`,
indexing that by ``(level, name)`` gives a :class:`arlmet.DataRecord`, and
``read()`` unpacks its values:

.. ipython:: python

   with arlmet.File("met.arl") as met:
       print(met.times[:2])
       rs = met[met.times[0]]
       record = rs[(1, "TEMP")]
       print(record.read().shape, "TEMP" in rs)
       print(rs.forecast, record.forecast, record.diffs)

``record.diffs`` lists the record's ``DIF*`` records (none in this file), and
``record.forecast`` is the record's own forecast hour, which can differ from the
time step's (``rs.forecast``, the index record's): see :doc:`/reference/format`.

Advanced authoring with File
----------------------------

Use :class:`arlmet.File` when you need exact control over the records written to
disk.

.. ipython:: python

   import numpy as np
   import pandas as pd

   grid = arlmet.Grid(
       projection=arlmet.Projection(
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
       ),
       nx=20,
       ny=20,
   )
   vertical_axis = arlmet.PressureAxis(levels=[0.0, 1000.0])
   time = pd.Timestamp("2024-07-18 00:00")

   prss = np.ones((grid.ny, grid.nx), dtype=np.float32)
   temp = np.ones((grid.ny, grid.nx), dtype=np.float32) * 280.0

   with arlmet.File(
       "custom.arl",
       mode="w",
       source="TEST",
       grid=grid,
       vertical_axis=vertical_axis,
   ) as arl:
       rs = arl.create_recordset(time, forecast=0)
       rs.create_datarecord("PRSS", 0, forecast=0, data=prss)
       rs.create_datarecord("TEMP", 1, forecast=3, data=temp)
       rs.create_datarecord("WWND", 1, forecast=3, data=temp, diff="DIFW")

This low-level path is the recommended workflow whenever different variables at
the same time need different forecast hours or explicit record-level control.
``File`` metadata (``source``, ``grid``, ``vertical_axis``) and the record
options (``forecast``, ``data``, ``diff``) are keyword-only.
:meth:`arlmet.File.add_record` is a shorthand that creates the time step's
record set on first use:

.. ipython:: python

   with arlmet.File(
       "added.arl", mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
   ) as arl:
       arl.add_record(time, "TEMP", 1, forecast=3, data=temp)

Each record copies its input, so you can refill the same array for the next
record. Records are held in memory until the file is flushed or closed. When writing
many time steps, call :meth:`arlmet.File.flush` after filling each one so memory
stays bounded by a single time step instead of the whole file.
:func:`arlmet.write_dataset` and :func:`arlmet.extract_subset` already do this.
Flushed record sets are on disk and can no longer be modified.

.. ipython:: python

   fields = {("PRSS", 0): prss, ("TEMP", 1): temp}
   steps = [(time + pd.Timedelta(hours=h), fields) for h in range(3)]

   with arlmet.File(
       "long.arl", mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
   ) as arl:
       for time, fields in steps:
           rs = arl.create_recordset(time, forecast=0)
           for (name, level), data in fields.items():
               rs.create_datarecord(name, level=level, forecast=0, data=data)
           arl.flush()  # write this time step and free its memory

   with arlmet.File("long.arl") as met:
       print(met.times)

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)
