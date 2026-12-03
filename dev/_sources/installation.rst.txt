Installation
============

Install the package from PyPI when you only need the core reader and writer:

.. code-block:: bash

   pip install arlmet

Install the optional remote-download dependencies when you want to fetch data
from the NOAA ARL archives:

.. code-block:: bash

   pip install "arlmet[archives]"

Dask is not installed with either. Install it (``pip install dask``) to read
with ``chunks=`` through xarray, as in the :doc:`quickstart`.

arl-met needs Python 3.11 or newer. Wheels are published for Linux (x86-64),
macOS and Windows; installing from source (the sdist, or a platform without a
wheel) builds a small C extension, so it needs a C compiler.

To work on arl-met itself (a development install, the tests, building these
docs), see :doc:`contributing`.
