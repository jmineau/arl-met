"""
Convert other models' output to ARL files.

Each converter turns one product's own output, opened with xarray, into the
Dataset :func:`arlmet.write_dataset` writes: ARL's four-character variable
names, the units HYSPLIT reads, rows from south to north, the vertical axis
HYSPLIT expects for the product, and ``attrs["diff"]`` where a ``DIF*`` record
follows. The Dataset can be looked at and plotted before anything is written.
These are Python versions of HYSPLIT's ``data2arl`` programs (``era52arl``,
``api2arl``,
``arw2arl``, ...), and ones for DWD's ICON and for the ERA5 files
flex_extract writes for FLEXPART, which HYSPLIT has none for.

Units follow what HYSPLIT reads, not always what its converter writes:
``TCLD`` is in percent (``metinp.f`` divides it by 100), the heat fluxes
``SHTF`` and ``LHTF`` are positive upward (``stbanl.f``), and the latent heat
flux is named ``LHTF`` (``metini.f``).
"""

from ._era5 import from_era5
from ._flex_extract import from_flex_extract
from ._gfs import GFS_HPBL, from_gfs
from ._icon import from_icon
from ._wrf import from_wrf

# Sphinx reads a data member's comment from the module that names it, so the
# constant is described here too (its value and full comment are in ``_gfs``).
#: NCEP's planetary boundary layer height, ``HPBL``, by its GRIB2 numbers: the
#: ``filter_by_keys`` and ``read_keys`` that open it on its own with cfgrib,
#: where ``open_datasets`` drops it (see :func:`~arlmet.converters.from_gfs`).
GFS_HPBL: dict[str, int]

__all__ = [
    "GFS_HPBL",
    "from_era5",
    "from_flex_extract",
    "from_gfs",
    "from_icon",
    "from_wrf",
]
