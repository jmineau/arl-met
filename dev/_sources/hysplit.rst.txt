How arl-met Follows HYSPLIT
===========================

arl-met follows HYSPLIT's own reader and writer wherever the format leaves room
for choice. Every agreement figure below comes from HYSPLIT v5.3.2's own
library, run by the Fortran drivers in ``validation/`` (the files, the points
and HYSPLIT's values are there, with the steps to run them again); the internal
grid (``metlvl``) is the one HYSPLIT 5.4.0 and later pick, which differs from
5.3.x only for model tops below about 1.1 km (``ZPH1(9)`` went from 9.88 to
8.88), and a run's own grid, from its ``MESSAGE`` file, can be passed as
``internal_grid``; ``extract_subset`` is checked against ``xtrct_grid`` built from the same
HYSPLIT source. The Fortran routines it matches:

.. list-table::
   :header-rows: 1

   * - HYSPLIT
     - What it does
     - In arl-met
   * - ``pakout`` / ``pakinp``
     - pack and unpack one field as byte differences; compute the checksum
     - :func:`arlmet.packing.pack`, :func:`arlmet.packing.unpack`, :func:`arlmet.packing.calculate_checksum`
   * - ``pakrec`` / ``pakndx``
     - write records and the index record; the checksum table is reset to 0 at
       each time step and filled only for the records packed
     - :meth:`arlmet.DataRecord.verify_checksum` treats a stored 0 as "none"
   * - ``metinp``
     - read a met file; never compares checksums
     - :meth:`arlmet.File.check` reads headers only
   * - ``metset.f``
     - read the 12 projection values raw (``12F7.0``)
     - read and written raw too; only :meth:`arlmet.Grid.calculate_coords`
       wraps longitudes
   * - ``gblset`` / ``gbl2xy``
     - place a longitude on a lat/lon grid: in 0-360, measured from
       ``sync_lon``, unless ``sync_lon < 0 <= pole_lon`` (``PRIME``)
     - :meth:`arlmet.Grid.subset` writes a crop as ``xtrct_grid`` does:
       ``sync_*`` its first cell with ``sync_lon`` in 0-360, ``pole_*`` its last
   * - ``stlmbr`` / ``stcm1p`` (set up in ``metini.f``)
     - the map projection of a projected grid: ``cone_angle`` alone picks
       polar stereographic (±90), Mercator (0) or a Lambert cone tangent there;
       ``grid_size`` holds at the reference latitude, ``tangent_lat``;
       ``stcm1p`` turns the plane by ``orientation`` about the reference point,
       and ``cnllxy`` cuts the projection 180 degrees from ``tangent_lon``
     - :attr:`arlmet.Projection.params`: ``lat_ts``, or a Lambert ``k_0`` that
       makes the scale 1 at ``tangent_lat``; agrees with the compiled routines
       within 0.001 cells on HRRR, NAM, NARR, NAMS and WRF files. A rotated
       cone moves ``lon_0`` by ``orientation / sin(cone_angle)`` instead, with
       PROJ's ``+over`` so the cut stays at HYSPLIT's (``Projection._rotation``,
       ``Grid._crs_lons``, ``Grid._lonlat_at``); it agrees within 0.0012 cells on
       Lambert and polar stereographic grids of both hemispheres turned up to 179
       degrees. A rotated Mercator grid raises ``NotImplementedError``
   * - ``prfcom``
     - choose the vertical conversion from the vertical flag
     - :meth:`arlmet.VerticalAxis.from_flag` and its subclasses
   * - ``prfcom`` / ``adv3nt``
     - build the profile at every grid point, then read a value at a position
       bilinearly from the four grid points around it
     - :func:`arlmet.sample_points` interpolates each of the four grid points'
       columns to the point's height, then blends them (``_ops/sample/``,
       ``node_plan``, which builds each grid point's column once for all the
       points around it); on HRRR, WRF, GFS, GDAS and NAM files it agrees with the
       compiled ``prfsig``/``prfprs``/``prfecm`` and ``adv3nt`` to float precision
   * - ``metlvl`` / ``zindex`` / ``prfend``
     - the run's internal vertical grid: ``metlvl`` picks one of six grids
       ``a k**2 + b k + c`` from the ``CONTROL`` top and the met's levels, and
       the levels follow the terrain with ``ZMDL = max(top, 25000)``
       (``runset.f``); a particle is read linear in sigma between two levels
       (``zindex``; ``hymodelc``'s particle output), at the first level below
       it; above a column's top ``prfend`` (and ``prfsig``'s tail) keeps
       temperature and winds and steps pressure down hydrostatically; without
       ``SHGT``, ``prfa``'s terrain from ``PRSS`` goes back into the terrain array
     - :func:`arlmet.sample_points` at heights (``model_top``, default 10000;
       ``_ops/sample/internal.py``); the grid matches
       ``metlvl`` on 16 made-up axes and 11 real files, and the values agree
       with the compiled routines (``zindex`` and ``adv3nt`` included) to float
       precision on HRRR, WRF, GFS, GDAS, NAM and NAMS files with tops of 10,
       25 and 40 km, except where an internal level lies within 0.1 m of a
       column's top (arl-met's gas constant and gravity, #150)
   * - ``prfsig`` / ``prfecm``
     - the sigma (flag 1, and flag 5 without WRF's hybrid coefficients) and
       hybrid (flag 4) profiles: heights from the ground
       (``PRSS``, ``T02M``) with the virtual temperature; ``prfsig`` takes each
       level's pressure from ``PRES`` when the file has it (``ZFLG``), ``prfecm``
       always from the levels; ``ln p`` linear in height
     - the column in ``_ops/sample/column.py``, which :func:`arlmet.z_agl` and
       :func:`arlmet.pressure` use too; on two HRRR columns it agrees with the
       compiled ``prfsig`` within 0.006 hPa
   * - ``prfprs``
     - the pressure-level (flag 2) profile: heights from ``HGTS``, the ground
       (``SHGT``, ``PRSS``, ``T02M``, ``U10M``) at the bottom, levels at or
       below the ground skipped, and with the internal levels also a level
       below the first of them (``IF(KL.GT.1)``); ``ln p`` linear in height
     - the column in ``_ops/sample/column.py``; ``TEMP`` and winds agree with the
       compiled ``prfprs`` within 0.001 on NAM12 and GDAS columns, pressure
       within 0.0006 hPa (float32 rounding of ``ln p``)
   * - ``prfter``
     - the terrain-following (flag 3) profile: a stored level ``Z*`` is
       ``Z* (1 - zsfc / ZMDLT)`` above the ground (``ZMDLT`` 20000 m, the
       ``CONTROL`` top's absolute value when it is negative, ``ZMDL`` for
       RAMS); the ground (``PRSS``, else ``prfa``'s from ``SHGT``; ``T02M``,
       else the first level's brought down adiabatically; ``U10M``) at the
       bottom; every variable, pressure from the ``PRES`` field included,
       linear in height; ``metlvl`` counts the stored heights as they are
     - :func:`arlmet.sample_points` at heights (``_ops/sample/column.py``,
       ``internal.py``); on 9 made-up flag 3 files (no real one was on
       hand) with tops of 3, 10, 25 and 40 km it agrees with the compiled
       ``prfter``, ``metlvl`` and ``zindex`` within 0.0002 K and m/s and
       0.002 hPa; a negative ``CONTROL`` top is not taken (``metlvl`` then
       picks a one-level grid)
   * - ``prfwrf``
     - the WRF (flag 5) profile: pressure from the ``PRES`` field, heights from
       WRF's hybrid coefficients (read from a side file, ``hybrid_wrfvcoords.txt``)
     - not used: the coefficients are not in the ARL file, so
       :class:`arlmet.WrfAxis` files take the ``prfsig`` path, pressure from
       ``PRES``
   * - ``xtrct_grid.f``
     - crop a met file to a grid window
     - :meth:`arlmet.Grid.window_from_bbox`, :func:`arlmet.extract_subset`
       (``tests/test_subset_slow.py`` compares the two on real files). The same
       cells on a lat/lon grid. On a projected grid ``xtrct_grid`` maps all four
       corners of the box but keeps the window of the south-west and north-east
       ones; arl-met keeps the window of the box's part on the grid, which,
       for a box inside the grid, holds ``xtrct_grid``'s and can be larger. A projected crop also keeps the
       source's sync point, where ``xtrct_grid`` writes the corner cell's
       latitude and longitude to 0.01 degree and so moves its crop by up to 0.15
       cells (:meth:`arlmet.Grid.subset`). On a GDAS1 file the two crops are
       identical; on HRRR they differ by less than one packing step, as each
       re-packs its own window (``validation/subset/``, run 2026-11-11)

Sampling at heights
-------------------

**Terrain-following (flag 3) files.** No real flag 3 file was on hand: on 9
made-up ones (tops of 3, 10, 25 and 40 km) ``sample_points`` agrees with
HYSPLIT's routines to 0.0002 K and m/s and 0.002 hPa. Before arl-met followed
``prfter``, it read a flag 3 file's stored levels as heights above the ground,
which is what ``file_levels=True`` still does. On the made-up file with terrain
up to 3300 m and a 25 km top that was off by up to 5.2 K and 3.9 m/s between
10 m and 5 km (0.5 K and 0.45 m/s on average) and 9.2 K above 5 km, with no
value below the first stored level or for pressure.

**The default is HYSPLIT's own top, 10000 m, not PYSTILT's 25000 m.**
``ZMDL``, where the sigma surfaces go flat, is 25000 m for every top up to
25 km, but the internal levels are not the same: ``metlvl`` counts the file's
levels up to the run's top and picks the first grid with more levels than that,
so a lower top usually gives a different grid (other heights, not just fewer
levels). On 11 real files (200 points between grid points, compared with
HYSPLIT's routines run with that top), a 10 km or 3 km top picks a different
grid than 25 km on 9 of them, so sampling those runs with the other top is off
by that much (measured when the default was 25 km, against runs with a 10 km
or 3 km top); HRRR, for example, has levels at 10, 30, 70, 130
m, ... rather than 10, 50, 120, 220 m, ..., and the default then differs from
that run's value by up to 3.4 K, 3.4 m/s and 0.7 hPa (the largest of
the 9 files, below the run's top layer). On the other 2 (GDAS 0.5° and GFS 0.25°,
whose grid is the same at every top), the lower top's levels are the first of the 25 km
grid, and the two agree to 0.007 (K, m/s, hPa) below the
top layer. A run whose top is not 10000 m, PYSTILT's default 25000 m
included, should pass it as ``model_top``.

``file_levels=True`` reads each grid point's column at the point's own height
above that grid point's ground, between the file's own levels, and above a
file's top gives NaN. That was what ``sample_points`` did at heights before it
followed HYSPLIT's internal levels, and it is no value HYSPLIT would give.
Against HYSPLIT's own routines run on real files with a 25 km top (200 points
between grid points of one time step, at heights from 2 m up), the largest
differences of ``file_levels=True`` are:

.. list-table::
   :header-rows: 1

   * - File
     - Below 10 m: K, m/s, hPa
     - 10 m to 5 km: K, m/s, hPa
   * - GDAS 1° (pressure levels)
     - 3.7, 0.47, 1.9
     - 3.8, 1.5, 1.1
   * - GDAS 0.5° (hybrid, no ``SHGT``)
     - 0.30, 0.63, 1.1
     - 0.49, 0.48, 0.44
   * - GFS 0.25° (hybrid)
     - 0.67, 0.79, 1.1
     - 0.73, 0.70, 0.13
   * - NAM 12 km (pressure levels)
     - 1.0, 0.79, 1.2
     - 2.1, 1.7, 0.62
   * - NAMS CONUS (hybrid)
     - 0.49, 0.22, 1.0
     - 2.2, 1.9, 0.35
   * - WRF 27 km (two days)
     - 3.1, 2.2, 1.1
     - 3.8, 3.5, 0.43
   * - HRRR (2020) and HRRR v1 (2017)
     - 4.6, 0.94, 1.1
     - 1.0, 2.4, 0.39
   * - WRF 1 km
     - 0.30, 1.9, 0.99
     - 0.14, 0.59, 0.084

The means are smaller: 0.05 to 0.6 K and 0.03 to 0.3 m/s below 10 m, 0.007
to 0.1 K and 0.01 to 0.1 m/s from 10 m to 5 km. Pressure below 10 m is off by 0.6 to 0.8 hPa
on average, because HYSPLIT's value there is the one at 10 m. Most of the
difference comes from the internal levels; below 5 km the terrain-following
sigma adds at most 0.07 K and 0.57 m/s (on the 1° GDAS grid) and less on finer
grids. With the default the same points agree with HYSPLIT's routines to
about 0.01 K, 0.01 m/s and 0.01 hPa on most files.

Which cells a crop keeps
------------------------

On a lat-lon grid a crop keeps the cells whose centers lie inside the box, edges
included. ``xtrct_grid`` takes the column nearest each edge, so it keeps the
same columns when the edges are on columns and can keep one more at an edge
between two (on GDAS 1, ``bbox=(-112.6, -70, -100.4, 70)`` is 14 columns there
and 12 here).

On a projected grid, whose crop :doc:`cropping` describes, arl-met departs from
``xtrct_grid``, which maps all four corners but keeps only the
rectangle between the south-west and north-east ones, wherever they fall. Its crop
can leave out the box's south-east and north-west corners, so a point there, such
as a receptor inside the box, can be off the cropped grid; and across the cut its
corners' indices mean nothing. For a box inside the grid, arl-met's crop holds
``xtrct_grid``'s and is often a few cells larger: for ``bbox=(-113.5, 39.5, -110.5, 42.0)`` on HRRR
it is 99 x 106 cells where ``xtrct_grid``'s is 99 x 79, with 14 more rows to the
south and 13 to the north. Crops of lat-lon grids (GFS, GDAS) are the same as
``xtrct_grid``'s.
