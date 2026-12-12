API Reference
=============

Use this reference when you want the exact signature, parameters, return
values, and class interfaces for arl-met. Most workflows start with
``open_dataset()``, ``write_dataset()``,
``extract_subset()``, or ``sample_points()``.

.. currentmodule:: arlmet

High-Level I/O
--------------

.. autosummary::
   :toctree: api
   :nosignatures:

   open_dataset
   write_dataset

File Operations
---------------

Transform ARL files: crop a subset or join files together. See the
:doc:`/guides/cropping` and :doc:`/guides/concatenating` guides.

.. autosummary::
   :toctree: api
   :nosignatures:

   extract_subset
   concat
   concat_by_time

Sampling Points
---------------

Interpolate variables at points, and the internal levels of a HYSPLIT run. See
the :doc:`/guides/sampling` guide.

.. autosummary::
   :toctree: api
   :nosignatures:

   sample_points
   internal_levels
   InternalLevels

Converting Other Models' Output
-------------------------------

Turn a model's own output, opened with xarray, into a Dataset that
``write_dataset()`` writes. See the :doc:`/guides/converting` guide.

.. autosummary::
   :toctree: api
   :nosignatures:

   converters.from_era5
   converters.from_flex_extract
   converters.from_gfs
   converters.from_icon
   converters.from_wrf
   converters.GFS_HPBL

Finding Files
-------------

Find the files that cover a time window by their headers, or summarize one file
cheaply with ``probe``. See the :doc:`/guides/cataloging` guide (:ref:`probing` covers
``probe``).

.. autosummary::
   :toctree: api
   :nosignatures:

   catalog
   Catalog
   probe
   Probe

Vertical Coordinates
--------------------

Derive pressure and height coordinates from an open Dataset. See the
:doc:`/guides/vertical` guide for coordinate-system details and limitations.

.. autosummary::
   :toctree: api
   :nosignatures:

   pressure
   z_agl
   z_msl
   vertical.hypsometric_z_agl
   vertical.R_D
   vertical.G

Xarray Accessor
---------------

The ``ds.arl`` accessor on a Dataset from ``open_dataset()``: its grid, vertical
axis and source.

.. currentmodule:: arlmet._xarray._accessor

.. autosummary::
   :toctree: api
   :nosignatures:

   ARLDatasetAccessor

.. currentmodule:: arlmet

Low-Level File Model
--------------------

.. autosummary::
   :toctree: api
   :nosignatures:

   File
   RecordSet
   DataRecord

Grid And Vertical Metadata
--------------------------

These are immutable, hashable value objects. Derive modified copies with
:func:`dataclasses.replace` (``Projection``, ``Grid``, ``GridWindow``) or by
constructing a new axis.

.. autosummary::
   :toctree: api
   :nosignatures:

   Projection
   Grid
   GridWindow
   VerticalAxis
   SigmaAxis
   PressureAxis
   TerrainAxis
   HybridAxis
   WrfAxis

Binary Metadata And Packing
---------------------------

The byte-level codec of the format. Most code never needs it, so ``arlmet``
does not import it; import each name from its module, e.g.
``from arlmet.record import IndexRecord``.

.. autosummary::
   :toctree: api
   :nosignatures:

   record.Header
   record.IndexRecord
   record.LvlInfo
   record.VarInfo
   packing.calculate_checksum
   packing.pack
   packing.unpack

Errors And Warnings
-------------------

Raised or emitted when file content is not valid ARL. ``ARLFormatError``
subclasses ``ValueError``, so ``except ValueError`` also catches it.

.. autosummary::
   :toctree: api
   :nosignatures:

   ARLFormatError
   ARLFormatWarning

Remote Archive Sources
----------------------

.. currentmodule:: arlmet.archives

.. autosummary::
   :toctree: api
   :nosignatures:

   ARCHIVES
   get_archive
   Archive
   SyncResult
   HRRRArchive
   HRRRv1Archive
   NAMArchive
   NAMSArchive
   GDASArchive
   GDAS0p5Archive
   GFSArchive
   NARRArchive
   ReanalysisArchive
   WRF27kmArchive
