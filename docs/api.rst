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
   :toctree: _autosummary
   :nosignatures:

   open_dataset
   write_dataset

File Operations
---------------

Transform ARL files: crop a subset, sample at points, or join files together.
See the :doc:`cropping`, :doc:`sampling`, and :doc:`concatenating` guides.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   extract_subset
   sample_points
   internal_levels
   InternalLevels
   concat
   concat_by_time

Converting Other Models' Output
-------------------------------

Turn a model's own output, opened with xarray, into a Dataset that
``write_dataset()`` writes. See the :doc:`converting` guide.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   converters.from_era5
   converters.from_flex_extract
   converters.from_gfs
   converters.from_icon
   converters.from_wrf
   converters.GFS_HPBL

Finding Files
-------------

Find the files that cover a time window by their headers. See the
:doc:`cataloging` guide.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   catalog
   Catalog

Probing One File
----------------

A cheap summary of one file, from two index records and a ``stat``. See
:ref:`probing` in the :doc:`cataloging` guide.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   probe
   Probe

Vertical Coordinates
--------------------

Derive pressure and height coordinates from an open Dataset. See the
:doc:`vertical` guide for coordinate-system details and limitations.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   pressure
   z_agl
   z_msl
   vertical.hypsometric_z_agl
   vertical.R_D
   vertical.G

Low-Level File Model
--------------------

.. autosummary::
   :toctree: _autosummary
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
   :toctree: _autosummary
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
   :toctree: _autosummary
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
   :toctree: _autosummary
   :nosignatures:

   ARLFormatError
   ARLFormatWarning

Remote Archive Sources
----------------------

.. currentmodule:: arlmet.archives

.. autosummary::
   :toctree: _autosummary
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
