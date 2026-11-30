"""Memory use of the ARL writers: peak during a write and what is held after."""

import gc
import io
import os
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import arlmet
from arlmet import File, extract_subset, open_dataset, write_dataset
from arlmet.vertical import PressureAxis

from ._helpers import make_test_grid

N_TIMES = 12


@pytest.fixture(autouse=True)
def _need_small_file_buffers(tmp_path):
    """
    Skip where the temp folder's filesystem sizes file buffers past Python's default.

    Python sizes each open file's buffer from ``st_blksize`` (128 KB on NFS and
    vast scratch, 4 KB on a local disk, not reported on Windows), and the peaks
    below assume buffers no larger than ``io.DEFAULT_BUFFER_SIZE``.
    """
    blksize = getattr(os.stat(tmp_path), "st_blksize", 0)  # absent on Windows
    if blksize > io.DEFAULT_BUFFER_SIZE:
        pytest.skip(
            f"temp folder's st_blksize is {blksize}, above io.DEFAULT_BUFFER_SIZE "
            f"({io.DEFAULT_BUFFER_SIZE}): file buffers would dominate the peaks"
        )


def write_multistep_source(path, n: int = 200) -> None:
    """
    Write a source with many time steps of large (n x n) fields.

    Array buffers then dominate Python object overhead in the measurements.
    """
    grid = make_test_grid(
        n, n, tangent_lat=0.1, tangent_lon=0.1, sync_lat=20.0, sync_lon=-120.0
    )
    vertical_axis = PressureAxis(levels=[1000.0, 900.0, 800.0])
    rng = np.random.default_rng(0)

    def field(mean: float, std: float) -> np.ndarray:
        return rng.normal(mean, std, (n, n)).astype(np.float32)

    with File(
        path, mode="w", source="TEST", grid=grid, vertical_axis=vertical_axis
    ) as arl:
        for hour in range(N_TIMES):
            rs = arl.create_recordset(
                pd.Timestamp("2024-07-18") + pd.Timedelta(hours=hour), forecast=0
            )
            rs.create_datarecord("PRSS", level=0, forecast=0, data=field(900, 5))
            for level in (1, 2):
                rs.create_datarecord(
                    "TEMP", level=level, forecast=0, data=field(280, 5)
                )
                rs.create_datarecord(
                    "WWND", level=level, forecast=0, data=field(0, 1), diff="DIFW"
                )


def traced_peak(func, destination, tries: int = 3) -> int:
    """
    Smallest peak traced memory (bytes) allocated while running ``func()``.

    Each try starts from a missing ``destination``. On macOS (Python 3.13) a
    run now and then also holds one stray block the size of the output file,
    which tracemalloc attributes to ``pathlib`` (issue #349); a real
    regression shows in every try, so the smallest peak is the measurement.
    """
    peaks = []
    for _ in range(tries):
        destination.unlink(missing_ok=True)
        gc.collect()
        tracemalloc.start()
        try:
            baseline = tracemalloc.get_traced_memory()[0]
            func()
            peaks.append(tracemalloc.get_traced_memory()[1] - baseline)
        finally:
            tracemalloc.stop()
    return min(peaks)


# Writers used to hold every record's float32, packed, and byte copies until
# close, peaking at ~6x the output size. Writing one time step at a time
# bounds the peak by one time step (~6/N_TIMES of the output).


# No bbox takes the byte-copy path; a crop unpacks and re-packs every record.
CROP_BBOX = (-118.0, 22.0, -102.0, 38.0)


@pytest.mark.parametrize("bbox", [None, CROP_BBOX], ids=["byte-copy", "repack"])
def test_extract_subset_peak_memory_is_one_time_step(tmp_path, bbox):
    source = tmp_path / "source.arl"
    destination = tmp_path / "subset.arl"
    write_multistep_source(source)

    peak = traced_peak(
        lambda: extract_subset(source, destination, bbox=bbox), destination
    )

    assert peak < destination.stat().st_size


def test_extract_subset_byte_copy_peak_memory_is_below_one_time_step(tmp_path):
    # The byte-copy path holds a few record-sized buffers (the record being
    # copied and the index record), not a whole time step (8 records here).
    source = tmp_path / "source.arl"
    destination = tmp_path / "subset.arl"
    write_multistep_source(source)

    peak = traced_peak(lambda: extract_subset(source, destination), destination)

    # Plus the input and output files' fixed I/O buffers, which do not grow
    # with the data (128 KiB each from Python 3.14, 8 KiB before).
    io_buffers = 2 * io.DEFAULT_BUFFER_SIZE
    assert peak < destination.stat().st_size / N_TIMES + io_buffers


def test_write_dataset_peak_memory_is_one_time_step(tmp_path):
    source = tmp_path / "source.arl"
    destination = tmp_path / "written.arl"
    write_multistep_source(source)
    # Load up front so the measurement covers only the writer's allocations.
    ds = open_dataset(source).load()
    ds["WWND"].attrs["diff"] = "DIFW"

    peak = traced_peak(lambda: write_dataset(ds, destination), destination)

    assert peak < destination.stat().st_size


def test_write_dataset_from_lazy_dataset_does_not_cache_source(tmp_path):
    # A lazy open_dataset() Dataset keeps its source records alive. Reads
    # used to cache each full field on its record (and each DIF record its
    # own copy), so writing it out held the whole source file in memory.
    source = tmp_path / "source.arl"
    destination = tmp_path / "written.arl"
    write_multistep_source(source)
    ds = open_dataset(source)  # lazy: each slice is read from disk while writing
    ds["WWND"].attrs["diff"] = "DIFW"

    peak = traced_peak(lambda: write_dataset(ds, destination), destination)

    assert peak < destination.stat().st_size


@pytest.mark.parametrize("bbox", [None, CROP_BBOX], ids=["byte-copy", "repack"])
def test_extract_subset_releases_buffers_without_gc(tmp_path, bbox):
    # File, RecordSet, and DataRecord reference each other, so after
    # extract_subset returns they are freed only by the cycle collector,
    # which can run long after the call. Their record buffers must not
    # wait with them.
    source = tmp_path / "source.arl"
    destination = tmp_path / "subset.arl"
    write_multistep_source(source)

    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    tracemalloc.start()
    try:
        extract_subset(source, destination, bbox=bbox)
        # Count only what lines of arlmet allocated and still hold: the process
        # total also takes in whatever else allocates meanwhile (coverage, pytest,
        # xdist's threads), which made this test fail on macOS now and then (issue #349).
        snapshot = tracemalloc.take_snapshot().filter_traces(
            [tracemalloc.Filter(True, str(Path(arlmet.__file__).parent / "*"))]
        )
        retained = sum(stat.size for stat in snapshot.statistics("filename"))
    finally:
        tracemalloc.stop()
        if gc_was_enabled:
            gc.enable()

    assert retained < 0.25 * destination.stat().st_size
