"""Test basic functionality of arlmet."""

import pkgutil
import re
from pathlib import Path

import arlmet
from arlmet import archives, converters, packing, record, vertical
from arlmet._xarray import _accessor

API = Path(__file__).parents[1] / "docs" / "reference" / "api.rst"


def test_version():
    """Test that version is defined."""
    assert hasattr(arlmet, "__version__")
    assert isinstance(arlmet.__version__, str)


def test_the_codec_is_public_only_in_record_and_packing():
    codec = {
        record: ["Header", "IndexRecord", "LvlInfo", "VarInfo"],
        packing: ["calculate_checksum", "pack", "unpack"],
    }
    for module, names in codec.items():
        for name in names:
            assert name in module.__all__
            assert name not in arlmet.__all__
            assert not hasattr(arlmet, name)
    assert {"R_D", "G"} <= set(vertical.__all__)
    assert {"catalog", "Catalog", "probe", "Probe"} <= set(arlmet.__all__)


def test_only_modules_with_names_of_their_own_are_public():
    public = {
        m.name
        for m in pkgutil.iter_modules(arlmet.__path__)
        if not m.name.startswith("_")
    }
    assert public == {"archives", "converters", "packing", "record", "vertical"}
    assert all(
        m.name.startswith("_") for m in pkgutil.iter_modules(converters.__path__)
    )


def test_api_rst_lists_every_public_name():
    """A name in a public ``__all__`` without a line in ``docs/reference/api.rst`` has no page."""
    listed = set(re.findall(r"^   (?:\w+\.)?(\w+)$", API.read_text(), re.MULTILINE))
    public = {
        name
        for module in (
            arlmet,
            archives,
            converters,
            packing,
            record,
            vertical,
            _accessor,
        )
        for name in module.__all__
    } - {"converters"}  # a module: its names are listed
    assert not public - listed, sorted(public - listed)
