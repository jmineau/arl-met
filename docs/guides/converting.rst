Converting Other Models' Output
===============================

HYSPLIT reads only ARL files, and NOAA publishes them for a few products (HRRR,
NAM, GDAS, GFS, ...; see :doc:`/guides/downloading`). For any other model, HYSPLIT ships
one Fortran ``data2arl`` program per product. ``arlmet.converters`` holds
Python versions of them, and converters for products HYSPLIT has none for. Each takes the product's own output, opened with
xarray, and returns a Dataset in the layout :func:`arlmet.write_dataset` writes:
ARL's four-character names, the units HYSPLIT reads, rows from south to north,
and the vertical axis HYSPLIT expects for the product. You can look at it, plot
it and change it before anything is written.

The converters so far:

- :func:`arlmet.converters.from_era5`: ECMWF's ERA5 reanalysis on pressure
  levels, as HYSPLIT's ``era52arl`` converts it, and on its model levels, as
  HYSPLIT's ``api2arl`` converts ECMWF's hybrid levels.
- :func:`arlmet.converters.from_flex_extract`: ERA5 as flex_extract writes it
  for FLEXPART, on model levels, which HYSPLIT has no converter for.
- :func:`arlmet.converters.from_gfs`: NCEP's GFS forecasts and GDAS analyses
  on pressure levels (``pgrb2`` files), as HYSPLIT's ``api2arl`` converts them.
- :func:`arlmet.converters.from_icon`: DWD's ICON-EU and ICON-D2 forecasts on
  their regular lat/lon grids and pressure levels, which HYSPLIT has no
  converter for.
- :func:`arlmet.converters.from_wrf`: WRF-ARW output (``wrfout`` files) on its
  own grid and model levels, as HYSPLIT's ``arw2arl`` converts it.

.. ipython:: python
   :suppress:

   import os

   import docs_examples

   docs_cwd = docs_examples.temp_workdir()

ERA5
----

Download the pressure-level and single-level fields from the Copernicus Climate
Data Store, for example with its ``cdsapi`` client (an account and API key are
needed). Ask for the same hours and area in both:

.. code-block:: python

   import cdsapi

   client = cdsapi.Client()
   when = {
       "product_type": ["reanalysis"],
       "year": ["2024"],
       "month": ["07"],
       "day": ["18"],
       "time": [f"{hour:02d}:00" for hour in range(24)],
       "area": [44, -116, 38, -110],  # north, west, south, east
       "data_format": "netcdf",
   }
   client.retrieve(
       "reanalysis-era5-pressure-levels",
       {
           **when,
           "variable": [
               "geopotential", "temperature", "u_component_of_wind",
               "v_component_of_wind", "vertical_velocity", "relative_humidity",
           ],
           "pressure_level": ["1000", "975", "950", "925", "900", "850", "800",
                              "700", "600", "500", "400", "300", "250", "200"],
       },
       "era5_pressure_levels.nc",
   )
   client.retrieve(
       "reanalysis-era5-single-levels",
       {
           **when,
           "variable": [
               "surface_pressure", "geopotential", "2m_temperature",
               "2m_dewpoint_temperature", "10m_u_component_of_wind",
               "10m_v_component_of_wind", "boundary_layer_height",
               "total_precipitation", "surface_sensible_heat_flux",
               "surface_latent_heat_flux", "surface_solar_radiation_downwards",
           ],
       },
       "era5_single_levels.zip",
   )

Open both with xarray. A single-level netCDF request that mixes instantaneous
fields with accumulated ones (precipitation, the fluxes) comes as a zip of two
files; open each and merge them. ``chunks={}`` keeps the values on disk until
they are written, one time step at a time:

.. code-block:: python

   import xarray as xr

   pressure_levels = xr.open_dataset("era5_pressure_levels.nc", chunks={})
   single_levels = xr.merge(
       [
           xr.open_dataset("data_stream-oper_stepType-instant.nc", chunks={}),
           xr.open_dataset("data_stream-oper_stepType-accum.nc", chunks={}),
       ],
       compat="override",
   )

GRIB files work the same way, opened with ``engine="cfgrib"`` (which needs the
``cfgrib`` package). Here two small made-up Datasets laid out as the netCDF
files are stand in for the download:

.. ipython:: python

   import arlmet

   pressure_levels, single_levels = docs_examples.era5_sample()
   pressure_levels

Convert them, look at the result, and write it:

.. ipython:: python

   ds = arlmet.converters.from_era5(pressure_levels, single_levels)
   ds
   ds["pressure"].values  # level 1 is the highest pressure
   ds["SHTF"].attrs  # W m-2, positive upward

.. ipython:: python

   arlmet.write_dataset(ds, "era5.arl")
   with arlmet.File("era5.arl") as met:
       print(met.grid, met.vertical_axis.levels)

The API page of :func:`~arlmet.converters.from_era5` lists every ERA5 variable
it converts and how. Variables it does not know are left out, so ask the Data
Store only for those you need.

How it differs from ``era52arl``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The values are what HYSPLIT reads, which is not always what ``era52arl``
writes:

- geopotential becomes height through ECMWF's gravity, 9.80665 m s-2
  (``era52arl`` multiplies by 0.102);
- the hourly totals of the heat fluxes and the downward solar radiation become
  W m-2 by dividing by 3600 s (``era52arl`` multiplies by 0.00028, so its
  ``DSWF`` is 0.8 % high);
- total cloud cover ``TCLD`` is in percent, as HYSPLIT reads it
  (``era52arl`` writes the 0 to 1 fraction);
- the heat fluxes ``SHTF`` and ``LHTF`` are positive upward, as HYSPLIT takes
  them: its stability routine (``stbanl.f``) reads a positive ``SHTF`` as the
  ground heating the air, and HYSPLIT changes the sign only for NAM's ``ETA``
  files (``prfcom.f``). ERA5's fluxes, and ``era52arl``'s, are positive
  downward, so HYSPLIT reads a sunny afternoon in an ``era52arl`` file as a
  stable surface layer;
- the latent heat flux is named ``LHTF``, which HYSPLIT reads (``era52arl``
  names it ``LTHF``).

As ``era52arl`` does, it writes a ``DIFW`` record after each ``WWND`` and a
``DIFR`` record after ``TPP1``, which keep what 8-bit packing leaves out.

What it does not do
~~~~~~~~~~~~~~~~~~~

- The ensemble (a ``number`` dimension) and forecast-step layouts (a ``step``
  dimension): each raises ``ValueError``. Select one ensemble member, or the
  valid times, first.
- Regridding: the converter writes the grid the input is on, which must be a
  regular latitude/longitude grid.
- Rain at steps longer than an hour: ``tp`` is the precipitation of the hour
  before each valid time, and HYSPLIT divides ``TPP1`` by the minutes between
  steps, so ERA5 taken every 3 hours would be read as a third of that hour's
  rate (:ref:`how HYSPLIT reads TPP1 <icon-tpp1>`). The converter warns when
  the steps are not an hour apart; download every hour for wet deposition. :func:`~arlmet.converters.from_flex_extract` warns
  the same.

ERA5 on model levels
~~~~~~~~~~~~~~~~~~~~

ERA5's own vertical grid is 137 hybrid sigma-pressure levels, which follow the
terrain near the ground: model level 137 is about 10 m above it. HYSPLIT reads
them as its hybrid levels (vertical flag 4), which is what
:func:`~arlmet.converters.from_era5` writes when the first Dataset is on model
levels. The Climate Data Store serves them from ECMWF's archive as
``reanalysis-era5-complete``, in GRIB, with a request in MARS's keywords:

.. code-block:: python

   client.retrieve(
       "reanalysis-era5-complete",
       {
           "class": "ea", "expver": "1", "stream": "oper", "type": "an",
           "date": "2024-07-18", "time": "00:00:00/to/23:00:00",
           "levtype": "ml", "levelist": "80/to/137",
           "param": "130/131/132/133/135",  # t, u, v, q, w
           "grid": "0.25/0.25", "area": "44/-116/38/-110",
       },
       "era5_model_levels.grib",
   )

Open it with cfgrib, which names the level dimension ``hybrid``, and pass the
single-level fields of the same hours, which must include the surface pressure
``sp``: HYSPLIT finds each level's pressure from it.

.. code-block:: python

   model_levels = xr.open_dataset(
       "era5_model_levels.grib",
       engine="cfgrib",
       backend_kwargs={"filter_by_keys": {"typeOfLevel": "hybrid"}},
   )
   ds = arlmet.converters.from_era5(model_levels, single_levels)

A made-up Dataset on five model levels stands in for the download here:

.. ipython:: python

   model_levels = docs_examples.era5_model_level_sample()
   ds = arlmet.converters.from_era5(model_levels, single_levels)
   ds.attrs["vertical_flag"]
   arlmet.write_dataset(ds, "era5_ml.arl")
   with arlmet.File("era5_ml.arl") as met:
       print(met.vertical_axis.levels)  # the ground as 1, then levels 137 to 100

Each ARL hybrid level is one number, as HYSPLIT's ``api2arl`` writes it: a
pressure offset in whole hPa plus a sigma, so that the level's pressure is
``offset + sigma * surface pressure`` (model level 120 is ``29.881``). The
Dataset's ``hybrid`` coordinate holds those numbers. Three
limits decide which levels can be written:

- The offsets of the levels above about model level 24 (near 5 hPa) round to
  the same whole hPa, so ``from_era5`` refuses them and names the first.
- HYSPLIT counts the surface as a level and stops at more than its ``MLVL``
  levels, 99 since version 5.3 (75 before; it is set when HYSPLIT is
  compiled), so it reads at most 98 above the ground: keep model levels 40 to
  137 (up to about 28 hPa), or fewer.
- The index record at the start of each time step lists every level's
  variables and must fit in one record of ``nx * ny`` bytes, so a small crop
  holds fewer levels: a 61 x 61 cell grid holds about 60 levels of five
  variables. :func:`arlmet.write_dataset` says when it does not fit.

The level is written in six characters, so where its offset is 100 hPa or
more its sigma keeps two decimals, and HYSPLIT reads some mid-troposphere
levels up to about 5 hPa from ERA5's pressure. ``api2arl``'s files are rounded
the same way.

ERA5 from flex_extract
~~~~~~~~~~~~~~~~~~~~~~

FLEXPART reads ERA5 from the files
`flex_extract <https://www.flexpart.eu/flex_extract/>`_ writes, one GRIB file
per hour (``EAyymmddhh``) holding the 137 model levels, the surface fields and
the precipitation. :func:`~arlmet.converters.from_flex_extract` turns them into
the same ARL hybrid Dataset as :func:`~arlmet.converters.from_era5` writes for
ERA5 on model levels, so HYSPLIT, or :func:`arlmet.sample_points`, can read the
met a FLEXPART run used. Open each file with :func:`cfgrib.open_datasets`, which
splits it into five Datasets, and pass them all:

.. code-block:: python

   import cfgrib

   files = ["EA23053118", "EA23053119", "EA23053120"]
   datasets = [ds for f in files for ds in cfgrib.open_datasets(f)]
   ds = arlmet.converters.from_flex_extract(datasets)
   arlmet.write_dataset(ds, "era5.arl")

The files are not ERA5 as the Climate Data Store serves it, which is why this
is its own converter:

- flex_extract has turned ERA5's hourly totals (the sensible heat flux, the
  net solar radiation, the surface stress, the precipitation) into rates at the
  valid time, but keeps their GRIB names and ``accum`` labels. They are read as
  the rates they are.
- Some fields are on longitudes from 0 to 360 and others from -180 to 180, on
  the same grid. All are put on 0 to 360, or on -180 to 180 when the grid crosses 0.
- The friction velocity ``USTR`` is made from the surface stress, as FLEXPART
  makes it, and the precipitation ``TPP1`` from the large-scale and convective
  rates.
- The solar radiation is net (``ssr``), not downward as ``from_era5``'s
  ``DSWF``.
- Only the lowest 98 model levels are kept (137 to 40, up to about 28 hPa),
  the most HYSPLIT 5.3 and later reads; for an older HYSPLIT, keep the lowest
  74 with ``ds.isel(level=slice(0, 74))``.

The files hold no boundary layer height, latent heat flux or pressure vertical
velocity (flex_extract's ``etadot`` is the rate of change of the hybrid
coordinate), so no ``PBLH``, ``LHTF`` or ``WWND`` is written: HYSPLIT finds
the mixed layer from the temperature profile and the vertical velocity from
the divergence of the wind.

GFS and GDAS
------------

NOAA publishes GFS and GDAS as ARL files (:doc:`/guides/downloading`), but only some
of them: the 0.25 degree GFS on its own hybrid levels, the 1 degree GDAS on
pressure levels. :func:`~arlmet.converters.from_gfs` converts NCEP's GRIB2
``pgrb2`` files themselves, so any cycle, forecast hour or resolution (0.25,
0.5 or 1 degree) can be written on pressure levels. NOAA keeps them in a public
bucket, ``https://noaa-gfs-bdp-pds.s3.amazonaws.com``, one file per cycle and
forecast hour:

.. code-block:: text

   gfs.20250901/00/atmos/gfs.t00z.pgrb2.0p25.f003     GFS, 0.25 degree, 3-hour forecast
   gdas.20250901/00/atmos/gdas.t00z.pgrb2.1p00.f000   GDAS, 1 degree, analysis

Open each file with cfgrib (``pip install cfgrib eccodes``), which splits a
GRIB2 file into one Dataset per kind of level, and pass all the Datasets of all
the files together. The boundary layer height needs a second open of each
file (below):

.. code-block:: python

   import cfgrib
   import xarray as xr

   files = ["gdas.t18z.pgrb2.1p00.f006", "gdas.t00z.pgrb2.1p00.f000"]
   datasets = [ds for f in files for ds in cfgrib.open_datasets(f)]
   hpbl = {
       "filter_by_keys": arlmet.converters.GFS_HPBL,
       "read_keys": list(arlmet.converters.GFS_HPBL),
   }
   datasets += [xr.open_dataset(f, engine="cfgrib", backend_kwargs=hpbl) for f in files]

Keep cfgrib's index files (its default, ``indexpath`` unset): without them it
reads the whole file again for every Dataset, and opening ten 0.25 degree
files can read hundreds of gigabytes. To convert a region, pass
``bbox=(west, south, east, north)``: each field is cropped before it is read
into memory.

Each valid time becomes one time step. An analysis has no precipitation or
fluxes, which a forecast accumulates or averages over its hours, so where two
files hold a field at the same valid time the shorter forecast is used: above,
the 00 UTC analysis gives the instantaneous fields and the 18 UTC cycle's
6-hour forecast the precipitation and fluxes, as NOAA's GDAS ARL files are
made. GFS empties its precipitation bucket every 6 hours (a 3-hour forecast
holds hours 0 to 3, a 6-hour forecast 0 to 6), which is what HYSPLIT reads in
``TPP6``. Here made-up Datasets laid out as cfgrib returns them stand in for
those two files:

.. ipython:: python

   datasets = docs_examples.gfs_sample()
   [list(d.data_vars) for d in datasets]
   ds = arlmet.converters.from_gfs(datasets)
   ds
   ds["forecast_hour"].values  # the analysis's

.. ipython:: python

   arlmet.write_dataset(ds, "gdas.arl")

The API page of :func:`~arlmet.converters.from_gfs` lists the GRIB2 variables
it converts. All the pressure levels of a file are written; to write fewer,
select them first, in the Dataset that holds ``gh``
(``d.sel(isobaricInhPa=[1000, 925, 850, 700, 500, 300, 200])``). NCEP's
planetary boundary layer height, ``HPBL``, is a local GRIB2 parameter that
ecCodes has no name for: cfgrib calls it ``unknown``, and
:func:`cfgrib.open_datasets` drops it from a forecast file, where a second
unnamed field shares its level. The second open above finds it by its
numbers (:data:`~arlmet.converters.GFS_HPBL`), and it is written as
``PBLH``; without it, no ``PBLH``. The GDAS files' instantaneous total cloud cover is
missing at every point, so they give no ``TCLD``. Like
``api2arl``, it writes no ``DIF*`` records.

ICON
----

DWD's ICON-EU (Europe, about 6.5 km) and ICON-D2 (Germany, about 2.2 km) are
published free at ``https://opendata.dwd.de/weather/nwp/``, each forecast on
its own grid and on a regular lat/lon grid; :func:`~arlmet.converters.from_icon`
converts the lat/lon files on pressure levels. DWD keeps a forecast for about
a day. Each file holds one variable at one level and one forecast step,
compressed with bzip2:

.. code-block:: text

   icon-eu/grib/00/t/icon-eu_europe_regular-lat-lon_pressure-level_2026110600_003_850_T.grib2.bz2
   icon-eu/grib/00/tot_prec/icon-eu_europe_regular-lat-lon_single-level_2026110600_003_TOT_PREC.grib2.bz2
   icon-eu/grib/00/hsurf/icon-eu_europe_regular-lat-lon_time-invariant_2026110600_HSURF.grib2.bz2

The pressure-level variables are ``fi``, ``t``, ``u``, ``v``, ``omega`` and
``relhum``; the API page of :func:`~arlmet.converters.from_icon` lists the
single-level ones it reads. Download those you need for every step, unpack
them (``bunzip2``) and open each with cfgrib, passing all the Datasets
together:

.. code-block:: python

   import glob

   import cfgrib

   files = sorted(glob.glob("icon-eu_europe_regular-lat-lon_*.grib2"))
   datasets = [ds for f in files for ds in cfgrib.open_datasets(f)]

The levels of each variable are stacked, and each valid time becomes one time
step. ICON's precipitation and surface fluxes are totals and means from the
start of the forecast (a 3-hour file holds hours 0 to 3); each is written as
the total or mean since the step before.

.. _icon-tpp1:

``TPP1`` is written as that precipitation, not divided by the hours of the
step, because HYSPLIT divides ``TPP1`` by the minutes between the two time
steps it reads (``advmet.f``): a value per hour would be read a third too
small at ICON-EU's 3-hourly steps (after hour 78), and hourly steps are
unchanged. What HYSPLIT does next depends on the branch. To weight
deposition it subtracts the previous step's ``TPP1`` at the point, unless the
sum of the field over the domain fell since then, so the rate it reads is not
the rain over the step at every step, for hourly files as for 3-hourly ones.
Otherwise (``IDSP=2``, or a trajectory run that writes rain) it sets the
previous value to 0 at whole multiples of the cycle (60 minutes for ``TPP1``),
which makes the rate the step's total over its length. The change makes 3-hourly steps read
as hourly ones do; it does not make HYSPLIT's deposition branch read the
step's rain rate.

A forecast's step 0 has no such interval, so its precipitation and fluxes are
missing records. So is the first time step when the files start after the
forecast's first interval (steps 1, 2, 3 or 3, 6 keep it): the step before it
is not among them. A forecast converted in pieces therefore has its first step
missing in each piece. As in :func:`~arlmet.converters.from_gfs`,
where two forecasts hold a field at the same valid time the shorter step is
used, so the first 6 hours of each run joined together give every time step
its fields. ICON's fluxes are positive downward; ``SHTF`` and ``LHTF`` are
written positive upward, as HYSPLIT takes them. Here made-up Datasets laid out
as cfgrib returns DWD's files stand in for one forecast's steps 0 to 3:

.. ipython:: python

   datasets = docs_examples.icon_sample()
   len(datasets), list(datasets[-1].data_vars)
   ds = arlmet.converters.from_icon(datasets)
   ds
   ds["TPP1"].mean(["lat", "lon"]).values  # m since the step before; none at step 0

.. ipython:: python

   arlmet.write_dataset(ds, "icon-eu.arl")

ICON's own grid (icosahedral, the only one DWD publishes for global ICON) and
its model levels (heights that follow the terrain, which no ARL vertical
coordinate describes) are not converted: remap the output to a lat/lon grid
and pressure levels first (for example with CDO) and write it as GRIB2 with
DWD's variable names. HYSPLIT has no ICON converter to compare with; the
files written are read by HYSPLIT's ``hycs_std``.

WRF
---

:func:`~arlmet.converters.from_wrf` converts WRF-ARW's ``wrfout`` netCDF files
on the model's own grid (Lambert conformal, polar stereographic or Mercator)
and levels, as ``arw2arl`` does with its default variables. Open the files of
one run together, joined along ``Time``, so that each hour's precipitation can
be taken from the run's accumulated totals:

.. code-block:: python

   import xarray as xr

   wrf = xr.open_mfdataset(
       "wrfout_d01_2013-06-30_*", combine="nested", concat_dim="Time"
   )

Here a small made-up run, laid out as xarray opens ``wrfout`` files, stands in
for them:

.. ipython:: python

   wrf = docs_examples.wrf_sample()
   ds = arlmet.converters.from_wrf(wrf)
   ds
   ds.arl.grid
   ds.arl.vertical_axis  # sigma levels, with the model top as offset

.. ipython:: python

   arlmet.write_dataset(ds, "wrf.arl")

The file has source ``AWRF``, which HYSPLIT reads as WRF. It keeps WRF's
staggered winds where WRF puts them, ``UWND`` on the west and ``VWND`` on the
south face of each cell, and HYSPLIT (and :func:`arlmet.sample_points`) read
them there. ``WWND`` is WRF's vertical velocity as a pressure tendency
(hPa s-1), and ``TPP1`` the precipitation since the time step before, each
with a ``DIF*`` record. ``arw2arl`` scales that precipitation to one hour
(``60/DELT``), but HYSPLIT divides ``TPP1`` by the time between steps, so
``from_wrf`` leaves it unscaled: output every 3 hours or 15 minutes is read as
hourly output is. The first time step has no earlier one to
take the rain from: it is 0 where the run starts and missing otherwise (as in
this example, which starts at hour 6), and HYSPLIT skips a missing record.
Join the files of one run only: where ``XTIME`` falls (two runs joined along
``Time``), ``from_wrf`` raises, since the second run's first step would get
minus the first run's rain; convert each run on its own and join the written
files with :func:`arlmet.concat`. A run with ``bucket_mm`` needs ``I_RAINC``
and ``I_RAINNC`` in the Dataset, which count the times each accumulation
emptied, and ``from_wrf`` raises without them.

Converted alongside ``arw2arl`` from the same four hours of a 12 km WRF run
(hourly output, where the two write the same ``TPP1``), every field matched
its file but the two it computes, ``TEMP`` and ``WWND``,
which differ in the last bits of single precision, as Fortran's and NumPy's
arithmetic do: ``TEMP`` mostly by 1e-4 K, and by one packing step (0.125 K)
at 0.006 % of its values; ``WWND`` by at most 6e-5 hPa s-1. ``arw2arl`` keeps the
lowest 50 levels unless told otherwise; all are kept here, and
``ds.isel(level=slice(0, 50))`` keeps fewer.

A run made with ``do_avgflx_em = 1`` also writes winds averaged over each
output interval and coupled to the column mass (``AVGFLX_RUM``, ...), which
``arw2arl -c2`` converts (NOAA's notes on its own WRF ARL files say HYSPLIT
did slightly better with them in limited testing). ``winds="averaged"``
writes those instead, as stored, with the fields HYSPLIT decouples them with
(``MUU0``, ``MUV0``, ``MSFT``, ``MSFU``, ``MSFV``); :func:`arlmet.sample_points`
decouples them too, while :func:`arlmet.open_dataset` returns the stored
values:

.. ipython:: python

   averaged = arlmet.converters.from_wrf(wrf, winds="averaged")
   averaged["UWND"].attrs  # mass-coupled, as stored
   sorted(set(averaged.data_vars) - set(ds.data_vars))

``arw2arl -c3`` adds the turbulent kinetic energy of the run's boundary-layer
scheme, which HYSPLIT's turbulence from TKE (``KBLT=3``) needs. ``tke=`` names
WRF's variable (``TKE_PBL``; ``TKE_MYJ`` or ``TKE`` in some WRF versions), with
either kind of winds. WRF stores it on the layer interfaces, so it is written
as ``TKEN`` at the bottom of each layer, as ``WWND`` is (``TKEU`` if it is on
the half levels):

.. ipython:: python

   with_tke = arlmet.converters.from_wrf(wrf, tke="TKE_PBL")
   with_tke["TKEN"].attrs

Check that the variable holds values: a run with the MYNN scheme
(``bl_pbl_physics = 5``) can leave ``TKE_PBL`` at zero and keep the TKE in
``QKE``, which is twice the TKE, on the half levels. Pass
``wrf.assign(TKE=wrf["QKE"] / 2)`` and ``tke="TKE"`` for those.

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)
