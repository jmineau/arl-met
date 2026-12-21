Developer notes
===============

Reference material for people changing arl-met itself. The rules a change must
keep (the ARL format rules and the design invariants) and the commands are in
`AGENTS.md <https://github.com/jmineau/arl-met/blob/main/AGENTS.md>`_; how to
send a change is in :doc:`/development/contributing`. The HYSPLIT routines arl-met matches are
in :doc:`/reference/hysplit`.

Module layout
-------------

.. code-block:: text

   src/arlmet/
     __init__.py    public exports
     _file.py       File: file handle, scan of index records, check(), factories
     _recordset.py  RecordSet: the records of one valid time
     record.py      DataRecord (one packed 2D field); public home of Header,
                    IndexRecord, LvlInfo, VarInfo
     _header.py     Header: the 50-byte record header codec, grid letter helpers
     _indexrecord.py IndexRecord, VarInfo, LvlInfo: the index record codec
     _grid.py       Projection, Grid, GridWindow: horizontal geometry only
     vertical.py    VerticalAxis (abstract) and SigmaAxis, PressureAxis,
                    TerrainAxis, HybridAxis, WrfAxis
     packing.py     pack(), unpack(), calculate_checksum()
     _pack.c        C extension arlmet._pack: pack_core and unpack_core,
                    HYSPLIT's pakout and pakinp
     _exceptions.py ARLFormatError, ARLFormatWarning
     _io.py         atomic_output(), reject_same_file(): safe output paths;
                    make_lock(), wait_for_lock(): the lock folders
     _time.py       ensure_timestamp()
     archives.py    Archive, HRRRArchive, NAMArchive, GDASArchive, ...;
                    ARCHIVES registry, get_archive(): NOAA archive downloads
     _download.py   one download of a file at a time across processes
     _sync.py       sync's MD5 checks, manifest and lock, and sync_files (what sync does per file)
     _catalog.py    catalog(), Catalog: a folder's files by their headers
     _probe.py      probe(), Probe: one file from two index records
     _ops/
       subset.py    extract_subset(), resolve_window(), normalize_levels()
       sample/      sample_points(), one step per module:
         points.py      sample_points(); one time step (_sample_time)
         horizontal.py  the points on the grid, bilinear weights, blending
         fields.py      a field as HYSPLIT's metinp reads it
         column.py      the column per vertical type (prfsig, prfprs, prfter, prfecm)
         profile.py     a variable's profile, read at a height, pressure or level
         internal.py    HYSPLIT's internal levels (metlvl, zindex, prfend)
       concat.py    concat(), concat_by_time()
     _xarray/
       dataset.py     open_dataset(), write_dataset(): the flat Dataset path
       _entrypoint.py ARLBackendEntrypoint: xr.open_dataset(..., engine="arl")
       _backend.py    ArlVariableArray (xarray BackendArray)
       _coords.py     the arl_grid coordinate codec, vertical-axis coordinates
       _accessor.py   ds.arl.grid, .vertical_axis, .source
       _vertical.py   pressure(), z_agl(), z_msl()
       _sampling.py   a Dataset in open_dataset's layout as a sample_points input
     converters/    other models' output to ARL files (on _xarray/)
       _era5.py       from_era5(): pressure or model levels (era52arl, api2arl)
       _l137.py       ECMWF's L137 model-level coefficients
       _flex_extract.py from_flex_extract(): flex_extract's ERA5 files
       _gfs.py        from_gfs(): GFS/GDAS GRIB2 on pressure levels (api2arl)
       _icon.py       from_icon(): DWD's ICON-EU/ICON-D2 GRIB2
       _wrf.py        from_wrf(): WRF-ARW output (arw2arl)
       _common.py     what the converters share: Conversion, field_variable, the lat/lon Dataset builder

Memory tests
------------

``tests/test_memory.py`` measures the writers with ``tracemalloc``: the peak
during :func:`~arlmet.extract_subset` (both the byte-copy path, without a bbox,
and the repack path, with one) and :func:`~arlmet.write_dataset` (including from
a lazy Dataset), and what is still held after they return with the garbage
collector disabled. Its grids are about 200x200, so array buffers dominate Python
object overhead.

Python sizes each open file's buffer from the filesystem's ``st_blksize``. On a
filesystem with a large block size (some network filesystems report 128 KB,
where a local disk reports 4 KB) each open file adds that much, so the module
skips there. Run it with the temporary directory on a local disk.

Examples in the docs
--------------------

The user guides run their examples when the docs are built (``just build-docs``,
as CI does), so they show real output and the build fails when one breaks. There
is no sample ARL file in the repository, and an example never downloads one, so
``docs/_ext/docs_examples.py`` writes small files of made-up values with
:func:`arlmet.write_dataset`. A page that reads a file starts with a block that
is run but not shown:

.. code-block:: rst

   .. ipython:: python
      :suppress:

      import os

      import docs_examples

      docs_cwd = docs_examples.temp_workdir()
      docs_examples.sample_file("met.arl")

``temp_workdir()`` changes to a new temporary folder, so the examples can write
files with short names, and the page ends with another such block,
``os.chdir(docs_cwd)``. ``sample_file()`` takes the valid times, and
``upper=False`` for surface variables only or ``projected=True`` for a Lambert
grid. A few things to know:

- An expression is echoed only at the top level of a block: ``print`` one inside
  a ``with`` or ``for``.
- A block that raises or warns fails the build, unless it has ``:okexcept:`` or
  ``:okwarning:``.
- All pages share one session, so each page imports what it uses.
- An example that downloads stays a plain ``code-block``, and its page says so.

Benchmarks
----------

Use real files from the archives for performance work, for example the July 2024
NCEP/NCAR Reanalysis month:

.. code-block:: python

   from arlmet.archives import get_archive

   get_archive("reanalysis").fetch("2024-07-01", "2024-07-01", dest_dir="met/")

This gives ``RP202407.gbl`` (73x144, 124 times, 18 levels). Measured on one
development machine, :func:`~arlmet.extract_subset` took about 2.1 s for
``bbox=(-170, 10, -40, 70)`` (repack path) and about 0.3 s for
``levels=[0, 1, 2, 3, 4]`` without a bbox (byte-copy path). A 614x428 NAM12 day
(``get_archive("nam12")``) took about 0.27 s for the same levels.

The references for the format itself are on the :doc:`/reference/format` page.
