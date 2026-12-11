Installation
============

Install the package from PyPI when you only need the core reader and writer:

.. code-block:: bash

   pip install arlmet

Install the optional remote-download dependencies when you want to fetch data
from the NOAA ARL archives:

.. code-block:: bash

   pip install "arlmet[archives]"

Nothing else is installed with either. The converters (:doc:`/guides/converting`) work on
what xarray has opened, so you add what that needs: ``netCDF4`` or ``h5netcdf``
for netCDF files, and ``cfgrib`` with ``eccodes`` for GRIB files (``pip install
cfgrib eccodes``). ``dask`` (``pip install dask``) is needed to read with
``chunks=`` or ``xr.open_mfdataset``, as in the :doc:`/getting_started/quickstart` and the
converting guide.

arl-met needs Python 3.11 or newer. Wheels are published for Linux (x86-64),
macOS and Windows; installing from source (the sdist, or a platform without a
wheel) builds a small C extension, so it needs a C compiler.

To work on arl-met itself (a development install, the tests, building these
docs), see :doc:`/development/contributing`.
