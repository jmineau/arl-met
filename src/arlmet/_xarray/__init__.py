"""Private xarray support: the ``arl`` engine, ``ds.arl``, and the helpers ``arlmet`` re-exports."""

from __future__ import annotations

from . import _accessor  # noqa: F401 — registers ds.arl accessor
from ._vertical import pressure, z_agl, z_msl
from .dataset import open_dataset, write_dataset

__all__ = [
    "open_dataset",
    "write_dataset",
    "pressure",
    "z_agl",
    "z_msl",
]
