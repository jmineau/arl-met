From Download to a HYSPLIT Run
==============================

This page takes the meteorology for one HYSPLIT or STILT run from nothing to a
checked file: download it cropped to the run's area, find the files for the
run's time window, join them into one file, check that file, and sample it
along a path. Each step links to the guide that covers it in full.

Download
--------

Download a day of HRRR, cropped to the run's area as each file arrives (this
needs ``pip install "arlmet[archives]"``). The example fetches five full HRRR
files, about 16 GB, and each is staged in ``dest_dir`` before its crop, so it
suits a disk with the room and a fast link. For a small first try, fetch one
monthly file of the NCEP/NCAR Reanalysis instead,
``ReanalysisArchive().fetch("2024-07-01", "2024-07-01", dest_dir="met")``: one
small file to find, check and sample, with valid times every 6 hours.

.. code-block:: python

   from arlmet.archives import HRRRArchive

   files = HRRRArchive().fetch(
       "2024-07-18 00:00",
       "2024-07-19 00:00",
       dest_dir="met",
       bbox=(-114.0, 39.0, -110.0, 42.0),
   )

For a backward run or a STILT run, crop around where the particles can go, not
around the receptors: HYSPLIT stops a particle that reaches the edge of the met,
so the box needs a margin on every side.

:doc:`/guides/downloading` covers the other archives, mirrors, and keeping a local copy
in step with NOAA (:doc:`/guides/mirroring`).

If your meteorology is model output, not NOAA's ARL files, skip the download:
convert it with a ``from_*`` converter, write it with
:func:`arlmet.write_dataset`, check the file (see below), and join the steps
here at "Find the files for the run". :doc:`/guides/converting` has each model.

The rest of this page runs when the docs are built, on a folder ``met/`` of four
small files of made-up values standing in for that download (:doc:`/getting_started/quickstart`
describes the values): six hourly time steps each, named by their first hour,
from ``20240718_00_hrrr`` to ``20240718_18_hrrr``.

.. ipython:: python
   :suppress:

   import os

   import pandas as pd

   import docs_examples

   docs_cwd = docs_examples.temp_workdir()
   os.mkdir("met")
   for first in pd.date_range("2024-07-18", periods=4, freq="6h"):
       hours = pd.date_range(first, periods=6, freq="h")
       docs_examples.sample_file(f"met/{first:%Y%m%d_%H}_hrrr", hours)

Find the files for the run
--------------------------

HYSPLIT needs every valid time from the one at or before the run's start to the
one at or after its end. :func:`arlmet.catalog` reads each file's index records
once, and :meth:`~arlmet.Catalog.covering` returns the files that hold those
times, in time order, whatever they are named. For a run from 02:30 to 13:00:

.. ipython:: python

   import arlmet

   files = arlmet.catalog("met").covering("2024-07-18 02:30", "2024-07-18 13:00")
   [path.name for path in files]

13:00 is the first valid time of the third file, so that file is needed too.
:doc:`/guides/cataloging` covers missing hours and the catalog's cache.

Join them into one file
-----------------------

HYSPLIT reads at most 12 files when each is its own grid, as a ``CONTROL`` file
with one number of grids gives them. :func:`arlmet.concat` copies the time steps
into one file, in time order, without repacking:

.. ipython:: python

   arlmet.concat(files, "run.arl")

:doc:`/guides/concatenating` has the limits and how to join a whole folder into daily
files.

Check the file
--------------

A file can open and still hold a time step written partway, or skip one, and
HYSPLIT then stops partway through the run. :meth:`arlmet.File.check` reads the
headers of every record and returns the problems it finds, an empty list for a
whole file:

.. ipython:: python

   with arlmet.File("run.arl") as met:
       print(met.check())

:doc:`/guides/checking` lists what it finds and what it does not.

Sample it along a path
----------------------

:func:`arlmet.sample_points` reads the variables at points, as HYSPLIT
interpolates them, here at heights above ground (``z_kind="agl"``) along a path
across the valley at the file's valid times:

.. ipython:: python

   path = pd.DataFrame(
       {
           "lon": [-112.4, -112.1, -111.8, -111.5],
           "lat": [40.4, 40.6, 40.8, 41.0],
           "z": [500.0, 800.0, 1200.0, 1500.0],
           "time": pd.date_range("2024-07-18 03:00", periods=4, freq="3h"),
       }
   )
   arlmet.sample_points("run.arl", path, ["UWND", "VWND", "TEMP"], z_kind="agl")

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)

:doc:`/guides/sampling` covers pressures and model levels, HYSPLIT's internal levels,
and winds on projected grids. ``run.arl`` is then the run's one meteorology
file: its folder and name are the two lines that follow the number of grids in
the ``CONTROL`` file.
