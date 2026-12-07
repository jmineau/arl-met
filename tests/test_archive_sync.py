"""
Tests for ``Archive.sync`` and ``Archive.fetch`` against a fake NOAA mirror.

The mirror is a local folder read through fsspec's ``file://``; no network access.
Two tests put a real, small ARL file on it and read the result back.
"""

import hashlib
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arlmet import File, _download, _sync, archives, open_dataset
from arlmet.archives import (
    Archive,
    GDASArchive,
    HRRRArchive,
    HRRRv1Archive,
    NARRArchive,
    ReanalysisArchive,
    SyncResult,
    WRF27kmArchive,
)

from .test_subset import write_subset_source

DAY = {"start": "2024-07-18 00:00", "end": "2024-07-18 23:00"}
HRRR_DAY = [
    "20240718_00-05_hrrr",
    "20240718_06-11_hrrr",
    "20240718_12-17_hrrr",
    "20240718_18-23_hrrr",
]


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


class FakeMirror:
    """A folder laid out like NOAA's bucket, with a ``listing.md5.txt`` per product."""

    def __init__(self, root: Path, archive: Archive, monkeypatch, start, end) -> None:
        """Serve *archive*'s files for ``[start, end]`` from *root*."""
        self.root = root
        self.product = archive._archive_path(archive.start_date).split("/")[0]
        self.listing: dict[str, str] = {}  # name -> md5 NOAA lists
        self.paths = {Path(p).name: p for p in archive.paths_for_range(start, end)}
        monkeypatch.setattr(
            archive, "_url", lambda path, mirror: f"file://{root}/{path}"
        )
        monkeypatch.setattr(archive, "_storage_options", lambda mirror: {})
        self.archive = archive

    def put(self, name: str, data: bytes, listed_md5: str | None = None) -> None:
        """Publish a file at its archive path; list *listed_md5* (default: its real MD5)."""
        path = self.root / self._path_of(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.listing[name] = listed_md5 or md5(data)
        self._write_listing()

    def _path_of(self, name: str) -> str:
        return self.paths[name]

    def _write_listing(self) -> None:
        text = "".join(f"{m}  {n}\n" for n, m in self.listing.items())
        folder = self.root / self.product
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "listing.md5.txt").write_text(text)


def content(name: str) -> bytes:
    return f"ARL data of {name}\n".encode() * 50


@pytest.fixture
def hrrr(tmp_path, monkeypatch):
    """A HRRR archive reading a fake mirror that holds the four files of 2024-07-18."""
    mirror = FakeMirror(tmp_path / "noaa", HRRRArchive(), monkeypatch, **DAY)
    for name in HRRR_DAY:
        mirror.put(name, content(name))
    return mirror


@pytest.fixture
def dest(tmp_path):
    return tmp_path / "local" / "hrrr"


def manifest_of(dest: Path) -> dict[str, dict[str, str]]:
    """Read the manifest as ``{path: {md5, noaa_md5, size, mtime_ns}}``."""
    manifest = {}
    for line in (dest / "arlmet-manifest.tsv").read_text().splitlines():
        md5_, noaa_md5, size, mtime_ns, rel = line.split("\t")
        manifest[rel] = {
            "md5": md5_,
            "noaa_md5": noaa_md5,
            "size": size,
            "mtime_ns": mtime_ns,
        }
    return manifest


def no_files(*args, **kwargs):
    raise AssertionError("a file was downloaded or read")


def hidden_files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob(".*")]


# ---------------------------------------------------------------------------
# New files
# ---------------------------------------------------------------------------


def test_missing_files_are_fetched_into_the_archive_layout(hrrr, dest):
    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    expected = [dest / "2024" / "07" / name for name in HRRR_DAY]
    assert result.downloaded == expected
    assert (
        result.adopted == result.unchanged == result.mismatched == result.failed == []
    )
    for name, path in zip(HRRR_DAY, expected, strict=True):
        assert path.read_bytes() == content(name)
    assert hidden_files(dest) == []  # no .partial file, no lock


def test_manifest_has_one_tab_separated_line_per_file(hrrr, dest):
    hrrr.archive.sync(dest_dir=dest, **DAY)

    manifest = manifest_of(dest)
    assert list(manifest) == [f"2024/07/{name}" for name in HRRR_DAY]  # sorted by path
    for name in HRRR_DAY:
        stat = (dest / "2024" / "07" / name).stat()
        assert manifest[f"2024/07/{name}"] == {
            "md5": md5(content(name)),
            "noaa_md5": md5(content(name)),
            "size": str(stat.st_size),
            "mtime_ns": str(stat.st_mtime_ns),
        }


def test_a_corrupt_download_is_rejected_and_leaves_nothing(hrrr, dest):
    bad = HRRR_DAY[1]
    hrrr.put(bad, content(bad), listed_md5=md5(b"what NOAA says it should be"))

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.failed == [dest / "2024" / "07" / bad]
    assert not (dest / "2024" / "07" / bad).exists()
    assert hidden_files(dest) == []
    assert len(result.downloaded) == 3  # the others went on
    assert f"2024/07/{bad}" not in manifest_of(dest)


def test_a_corrupt_download_does_not_replace_the_old_copy(hrrr, dest):
    hrrr.archive.sync(dest_dir=dest, **DAY)
    name = HRRR_DAY[0]
    old = (dest / "2024" / "07" / name).read_bytes()
    # NOAA corrects the file, but what the server sends does not match its list.
    hrrr.put(name, b"new bytes", listed_md5=md5(b"other bytes"))

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.failed == [dest / "2024" / "07" / name]
    assert (dest / "2024" / "07" / name).read_bytes() == old
    assert hidden_files(dest) == []


def test_a_file_missing_on_the_mirror_fails_and_the_run_goes_on(hrrr, dest):
    (hrrr.root / hrrr._path_of(HRRR_DAY[2])).unlink()

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.failed == [dest / "2024" / "07" / HRRR_DAY[2]]
    assert len(result.downloaded) == 3


def test_a_name_noaa_does_not_list_is_not_fetched(hrrr, dest):
    del hrrr.listing[HRRR_DAY[3]]
    hrrr._write_listing()

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert [p.name for p in result.downloaded] == HRRR_DAY[:3]
    assert not (dest / "2024" / "07" / HRRR_DAY[3]).exists()


def test_start_and_end_limit_the_files(hrrr, dest):
    result = hrrr.archive.sync(
        dest_dir=dest, start="2024-07-18 07:00", end="2024-07-18 13:00"
    )

    assert [p.name for p in result.downloaded] == HRRR_DAY[1:3]


def test_start_and_end_come_first_as_in_fetch(hrrr, dest):
    result = hrrr.archive.sync("2024-07-18 07:00", "2024-07-18 13:00", dest_dir=dest)

    assert [p.name for p in result.downloaded] == HRRR_DAY[1:3]


def test_dest_dir_is_required_and_keyword_only(hrrr, dest):
    with pytest.raises(TypeError):
        hrrr.archive.sync(**DAY)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        hrrr.archive.sync(dest)  # type: ignore[misc]


def test_whole_archive_by_default(hrrr, dest):
    result = hrrr.archive.sync(
        dest_dir=dest
    )  # start_date to now: only the listed files count

    assert [p.name for p in result.downloaded] == HRRR_DAY


def test_time_zone_aware_range_is_read_as_utc(hrrr, dest):
    result = hrrr.archive.sync(
        dest_dir=dest, start="2024-07-17 20:00-04:00", end="2024-07-18 02:00-04:00"
    )  # 2024-07-18 00:00 to 06:00 UTC

    assert [p.name for p in result.downloaded] == HRRR_DAY[:2]


def test_an_empty_listing_raises(hrrr, dest):
    hrrr.listing.clear()
    hrrr._write_listing()

    with pytest.raises(ValueError, match="no 'md5  name' lines"):
        hrrr.archive.sync(dest_dir=dest, **DAY)


# ---------------------------------------------------------------------------
# A run with nothing to do
# ---------------------------------------------------------------------------


def test_an_unchanged_run_reads_nothing(hrrr, dest, monkeypatch):
    first = hrrr.archive.sync(dest_dir=dest, **DAY)
    monkeypatch.setattr(archives, "_md5_of_file", no_files)
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    second = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert second.unchanged == first.downloaded
    assert second.downloaded == second.adopted == second.mismatched == []


def test_a_file_noaa_corrected_is_replaced_where_it_is(hrrr, dest):
    hrrr.archive.sync(dest_dir=dest, **DAY)
    name = HRRR_DAY[1]
    hrrr.put(name, b"corrected by NOAA")

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    path = dest / "2024" / "07" / name
    assert result.downloaded == [path]
    assert len(result.unchanged) == 3
    assert path.read_bytes() == b"corrected by NOAA"
    entry = manifest_of(dest)[f"2024/07/{name}"]
    assert entry["md5"] == entry["noaa_md5"] == md5(b"corrected by NOAA")
    assert hidden_files(dest) == []


def test_a_deleted_file_is_fetched_again(hrrr, dest):
    hrrr.archive.sync(dest_dir=dest, **DAY)
    gone = dest / "2024" / "07" / HRRR_DAY[0]
    gone.unlink()

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.downloaded == [gone]
    assert gone.read_bytes() == content(HRRR_DAY[0])


# ---------------------------------------------------------------------------
# A folder that was filled another way
# ---------------------------------------------------------------------------


def test_v1_files_in_one_flat_folder_are_adopted_not_downloaded_again(
    tmp_path, dest, monkeypatch
):
    """The real mirror: HRRR v1 files sit flat, NOAA's layout is YYYY/MM/."""
    mirror = FakeMirror(
        tmp_path / "noaa",
        HRRRv1Archive(),
        monkeypatch,
        "2019-01-01",
        "2019-01-01 23:00",
    )
    names = [f"hysplit.20190101.{h:02d}z.hrrra" for h in (0, 6, 12, 18)]
    dest.mkdir(parents=True)
    for name in names:
        mirror.put(name, content(name))
        (dest / name).write_bytes(content(name))
    monkeypatch.setattr(mirror.archive, "_download", no_files)

    result = mirror.archive.sync(
        dest_dir=dest, start="2019-01-01", end="2019-01-01 23:00"
    )

    assert result.adopted == [dest / name for name in names]
    assert result.downloaded == []
    assert not (dest / "2019").exists()  # nothing was made in NOAA's layout
    manifest = manifest_of(dest)
    assert list(manifest) == names
    assert manifest[names[0]]["md5"] == md5(content(names[0]))


def test_a_second_run_over_a_flat_folder_reads_nothing(tmp_path, dest, monkeypatch):
    mirror = FakeMirror(
        tmp_path / "noaa",
        HRRRv1Archive(),
        monkeypatch,
        "2019-01-01",
        "2019-01-01 05:00",
    )
    name = "hysplit.20190101.00z.hrrra"
    dest.mkdir(parents=True)
    mirror.put(name, content(name))
    (dest / name).write_bytes(content(name))
    kwargs = {"start": "2019-01-01", "end": "2019-01-01 05:00"}
    mirror.archive.sync(dest_dir=dest, **kwargs)
    monkeypatch.setattr(archives, "_md5_of_file", no_files)
    monkeypatch.setattr(mirror.archive, "_download", no_files)

    result = mirror.archive.sync(dest_dir=dest, **kwargs)

    assert result.unchanged == [dest / name]


def test_a_copy_in_some_other_folder_layout_is_found_by_name(hrrr, dest, monkeypatch):
    elsewhere = dest / "old" / "disk2" / "2024"
    elsewhere.mkdir(parents=True)
    for name in HRRR_DAY:
        (elsewhere / name).write_bytes(content(name))
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.adopted == [elsewhere / name for name in HRRR_DAY]
    assert not (dest / "2024" / "07").exists()


def test_a_copy_in_a_linked_folder_is_found(hrrr, dest, tmp_path, monkeypatch):
    other_disk = tmp_path / "other_disk"
    other_disk.mkdir()
    for name in HRRR_DAY:
        (other_disk / name).write_bytes(content(name))
    dest.mkdir(parents=True)
    (dest / "2024").symlink_to(other_disk, target_is_directory=True)
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.adopted == [dest / "2024" / name for name in HRRR_DAY]


def test_a_wrong_existing_file_is_reported_and_left_alone(hrrr, dest):
    name = HRRR_DAY[2]
    path = dest / name
    dest.mkdir(parents=True)
    path.write_bytes(b"short file from a killed transfer")

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.mismatched == [path]
    assert path.read_bytes() == b"short file from a killed transfer"
    assert not (dest / "2024" / "07" / name).exists()  # not fetched elsewhere either
    assert len(result.downloaded) == 3
    entry = manifest_of(dest)[name]  # recorded, with its own MD5 apart from NOAA's
    assert entry["md5"] == md5(b"short file from a killed transfer")
    assert entry["noaa_md5"] == md5(content(name))


def test_a_mismatched_file_is_reported_again_without_being_read(
    hrrr, dest, monkeypatch
):
    name = HRRR_DAY[2]
    dest.mkdir(parents=True)
    (dest / name).write_bytes(b"short file from a killed transfer")
    hrrr.archive.sync(dest_dir=dest, **DAY)
    monkeypatch.setattr(archives, "_md5_of_file", no_files)
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.mismatched == [dest / name]
    assert len(result.unchanged) == 3
    assert result.downloaded == result.adopted == result.failed == []


def test_a_mismatched_file_is_replaced_when_noaa_corrects_its_file(hrrr, dest):
    name = HRRR_DAY[2]
    dest.mkdir(parents=True)
    (dest / name).write_bytes(b"short file from a killed transfer")
    hrrr.archive.sync(dest_dir=dest, **DAY)
    hrrr.put(name, b"corrected by NOAA")

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.downloaded == [dest / name]
    assert result.mismatched == []
    assert (dest / name).read_bytes() == b"corrected by NOAA"
    entry = manifest_of(dest)[name]
    assert entry["md5"] == entry["noaa_md5"] == md5(b"corrected by NOAA")


def test_a_file_changed_in_place_is_read_again(hrrr, dest, monkeypatch):
    hrrr.archive.sync(dest_dir=dest, **DAY)
    path = dest / "2024" / "07" / HRRR_DAY[0]
    path.write_bytes(b"edited")  # a new size

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.mismatched == [path]
    assert len(result.unchanged) == 3
    assert path.read_bytes() == b"edited"  # reported, not overwritten
    assert manifest_of(dest)[f"2024/07/{HRRR_DAY[0]}"]["md5"] == md5(b"edited")
    # Putting the right bytes back is noticed too (same size, new modification time).
    path.write_bytes(content(HRRR_DAY[0]))
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.adopted == [path]
    assert result.mismatched == []


def test_a_new_mtime_alone_makes_a_file_be_read_again(hrrr, dest, monkeypatch):
    hrrr.archive.sync(dest_dir=dest, **DAY)
    path = dest / "2024" / "07" / HRRR_DAY[0]
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    reads = []
    real = archives._md5_of_file
    monkeypatch.setattr(archives, "_md5_of_file", lambda p: reads.append(p) or real(p))

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert reads == [path]
    assert result.adopted == [path]
    assert len(result.unchanged) == 3


def test_the_copy_at_the_archive_path_wins_over_another(hrrr, dest):
    name = HRRR_DAY[0]
    (dest / "2024" / "07").mkdir(parents=True)
    (dest / "0_old").mkdir()  # sorts before "2024"
    (dest / "0_old" / name).write_bytes(b"not the file")
    (dest / "2024" / "07" / name).write_bytes(content(name))

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert result.adopted == [dest / "2024" / "07" / name]
    assert result.mismatched == []


def test_hidden_files_and_folders_are_not_copies(hrrr, dest):
    name = HRRR_DAY[0]
    (dest / ".trash").mkdir(parents=True)
    (dest / ".trash" / name).write_bytes(content(name))
    (dest / f".{name}.abc123.partial").write_bytes(b"half")

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert dest / "2024" / "07" / name in result.downloaded
    assert (dest / f".{name}.abc123.partial").exists()  # not touched


def test_files_noaa_does_not_list_are_left_alone(hrrr, dest):
    dest.mkdir(parents=True)
    keep = [dest / "20240718_00-05_hrrr~20240719123000~", dest / "notes.txt"]
    for path in keep:
        path.write_bytes(b"mine")

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert all(path.read_bytes() == b"mine" for path in keep)
    assert len(result.downloaded) == 4


def test_the_manifest_drops_a_file_that_is_gone_and_keeps_the_rest(hrrr, dest):
    hrrr.archive.sync(dest_dir=dest, **DAY)
    other = dest / "2024" / "07" / "some_other_file"
    other.write_bytes(b"x")
    stat = other.stat()
    with open(dest / "arlmet-manifest.tsv", "a") as f:
        f.write(
            f"{md5(b'x')}\t{md5(b'x')}\t1\t{stat.st_mtime_ns}\t2024/07/some_other_file\n"
        )
        f.write(f"{md5(b'y')}\t{md5(b'y')}\t1\t5\t2024/07/deleted_file\n")

    hrrr.archive.sync(dest_dir=dest, **DAY)

    manifest = manifest_of(dest)
    assert "2024/07/some_other_file" in manifest
    assert "2024/07/deleted_file" not in manifest


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def test_dry_run_writes_and_reads_nothing(hrrr, dest, monkeypatch):
    monkeypatch.setattr(archives, "_md5_of_file", no_files)
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, dry_run=True, **DAY)

    assert result.dry_run
    assert result.downloaded == [dest / "2024" / "07" / name for name in HRRR_DAY]
    assert not dest.exists()  # not even the folder


def test_dry_run_lists_what_it_would_check_without_reading_it(hrrr, dest, monkeypatch):
    dest.mkdir(parents=True)
    (dest / HRRR_DAY[0]).write_bytes(content(HRRR_DAY[0]))
    monkeypatch.setattr(archives, "_md5_of_file", no_files)
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, dry_run=True, **DAY)

    assert result.adopted == [dest / HRRR_DAY[0]]
    assert len(result.downloaded) == 3
    assert sorted(p.name for p in dest.iterdir()) == [
        HRRR_DAY[0]
    ]  # no manifest, no lock


# ---------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------


@pytest.fixture
def fast_polling(monkeypatch):
    monkeypatch.setattr(_download, "_FETCH_POLL", 0.02)


@contextmanager
def a_run_in_progress(dest):
    """Stand in for a live sync: a ``.partial`` file under *dest* that grows."""
    done = threading.Event()
    partial = dest / ".20240718_00-05_hrrr.abcdef012345.partial"

    def grow():
        with open(partial, "ab") as f:
            while not done.is_set():
                f.write(b"x")
                f.flush()
                time.sleep(0.01)

    thread = threading.Thread(target=grow)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        partial.unlink()


def make_stale_lock(dest):
    lock = dest / ".arlmet-sync.lock"
    lock.mkdir(parents=True)
    (lock / "owner").write_text(
        "host node42, process 7, started 2024-07-18 05:30:00 UTC\n"
    )
    return lock


def test_a_second_run_is_refused_while_the_first_holds_the_lock(
    hrrr, dest, fast_polling
):
    lock = make_stale_lock(dest)

    with (
        a_run_in_progress(dest),
        pytest.raises(RuntimeError, match=r"node42.*started 2024-07-18 05:30:00 UTC"),
    ):
        hrrr.archive.sync(dest_dir=dest, **DAY)

    assert (lock / "owner").exists()  # the first run's lock is not removed
    assert list(dest.rglob("2024")) == []  # nothing fetched


def test_a_lock_left_by_a_killed_run_is_taken_over(
    hrrr, dest, fast_polling, monkeypatch
):
    monkeypatch.setattr(_download, "_FETCH_STALL", 0.2)
    make_stale_lock(dest)  # nothing in the folder changes

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert len(result.downloaded) == 4
    assert not (dest / ".arlmet-sync.lock").exists()


def test_a_run_inside_a_run_is_refused(hrrr, dest, monkeypatch, fast_polling):
    real_download = hrrr.archive._download

    def download_then_start_another_run(*args, **kwargs):
        with (
            a_run_in_progress(dest),
            pytest.raises(RuntimeError, match="Another sync holds the lock"),
        ):
            hrrr.archive.sync(dest_dir=dest, **DAY)
        return real_download(*args, **kwargs)

    monkeypatch.setattr(hrrr.archive, "_download", download_then_start_another_run)

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert len(result.downloaded) == 4
    assert not (dest / ".arlmet-sync.lock").exists()


def test_the_lock_is_removed_after_an_error(hrrr, dest, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(hrrr.archive, "_download", boom)

    with pytest.raises(RuntimeError, match="boom"):
        hrrr.archive.sync(dest_dir=dest, **DAY)

    assert not (dest / ".arlmet-sync.lock").exists()
    assert hidden_files(dest) == []


def test_the_manifest_keeps_what_was_checked_before_an_error(hrrr, dest, monkeypatch):
    real_download = hrrr.archive._download
    calls = []

    def second_one_fails(url, target, opts, **kwargs):
        calls.append(target)
        if len(calls) == 2:
            raise RuntimeError("killed")
        return real_download(url, target, opts, **kwargs)

    monkeypatch.setattr(hrrr.archive, "_download", second_one_fails)

    with pytest.raises(RuntimeError, match="killed"):
        hrrr.archive.sync(dest_dir=dest, **DAY)

    assert list(manifest_of(dest)) == [f"2024/07/{HRRR_DAY[0]}"]


# ---------------------------------------------------------------------------
# Products whose files are not 6-hourly, and the helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("archive", "start", "end", "expected"),
    [
        (
            GDASArchive(),  # weekly: w1 is days 1 to 7, w5 days 29 to the end
            "2024-07-01",
            "2024-07-31",
            [f"2024/gdas1.jul24.w{n}" for n in range(1, 6)],
        ),
        (
            ReanalysisArchive(),
            "2024-01-15",
            "2024-03-02",
            [f"2024/RP2024{m:02d}.gbl" for m in (1, 2, 3)],
        ),
        (
            NARRArchive(),
            "2019-11-30",
            "2019-12-01",
            ["2019/NARR201911", "2019/NARR201912"],
        ),
    ],
    ids=["weekly", "monthly", "monthly-narr"],
)
def test_weekly_and_monthly_products_land_in_their_archive_layout(
    tmp_path, dest, monkeypatch, archive, start, end, expected
):
    mirror = FakeMirror(tmp_path / "noaa", archive, monkeypatch, start, end)
    for name in mirror.paths:
        mirror.put(name, content(name))

    result = archive.sync(dest_dir=dest, start=start, end=end)

    assert result.downloaded == [dest / rel for rel in expected]
    assert result.failed == []


class WRFMirror(FakeMirror):
    """NOAA's WRF 27 km layout: a list per sub-product, with names as ``{year}/{name}``."""

    def _write_listing(self) -> None:
        text = "".join(f"{m}  {n[11:15]}/{n}\n" for n, m in self.listing.items())
        (self.root / "wrf27km").mkdir(parents=True, exist_ok=True)
        (self.root / "wrf27km" / f"listing.{self.archive.kind}.md5.txt").write_text(
            text
        )


@pytest.mark.parametrize("kind", ["avg", "inst"])
def test_wrf27km_syncs_one_sub_product_from_its_own_list(
    tmp_path, dest, monkeypatch, kind
):
    archive = WRF27kmArchive(kind=kind)
    start, end = "2024-07-31", "2024-08-01"
    mirror = WRFMirror(tmp_path / "noaa", archive, monkeypatch, start, end)
    for name in mirror.paths:
        mirror.put(name, content(name))

    result = archive.sync(dest_dir=dest, start=start, end=end)

    expected = [
        dest / "2024" / "07" / "wrfout_d01_20240731.ARL",
        dest / "2024" / "08" / "wrfout_d01_20240801.ARL",
    ]
    assert result.downloaded == expected
    assert result.failed == []
    assert all(p.read_bytes() == content(p.name) for p in expected)

    again = archive.sync(dest_dir=dest, start=start, end=end)
    assert again.unchanged == expected
    assert again.downloaded == []


def test_names_of_a_listing_with_no_archive_path_are_skipped(hrrr, dest):
    hrrr.listing["listing_prev.md5.txt"] = md5(b"x")
    hrrr.listing["somebody_elses_file"] = md5(b"y")
    hrrr._write_listing()

    result = hrrr.archive.sync(dest_dir=dest, **DAY)

    assert len(result.downloaded) == 4


def test_parse_md5_lines_reads_md5sum_output():
    text = (
        f"{'A' * 32}  plain\n"
        f"{'b' * 32} *binary mode\r\n"
        "\n"
        "not a line\n"
        f"{'c' * 31}  too short\n"
        f"{'d' * 32}  has two  spaces\n"
        f"{'e' * 32}  twice\n"
        f"{'f' * 32}  twice\n"
    )

    assert _sync._parse_md5_lines(text) == {
        "plain": "a" * 32,
        "binary mode": "b" * 32,
        "has two  spaces": "d" * 32,
        "twice": "f" * 32,
    }


def test_download_without_a_checksum_is_unchanged(tmp_path):
    src = tmp_path / "src"
    src.write_bytes(b"abc")
    dest = tmp_path / "out"

    HRRRArchive()._download(f"file://{src}", dest, {})

    assert dest.read_bytes() == b"abc"


def test_repr_gives_counts_not_paths():
    result = SyncResult(downloaded=[Path("a"), Path("b")], failed=[Path("c")])

    assert repr(result) == (
        "SyncResult(downloaded=2, adopted=0, unchanged=0, mismatched=0, failed=1, "
        "dry_run=False)"
    )


def test_sync_needs_fsspec(hrrr, dest, monkeypatch):
    monkeypatch.setitem(sys.modules, "fsspec", None)

    with pytest.raises(ImportError, match=r"Archive\.sync"):
        hrrr.archive.sync(dest_dir=dest, **DAY)


def test_the_default_end_is_now(dest, monkeypatch):
    seen = []
    archive = HRRRArchive()

    def record(start, end):
        seen.append((start, end))
        return []

    monkeypatch.setattr(archive, "paths_for_range", record)
    monkeypatch.setattr(archive, "_url", lambda path, mirror: "file:///nonexistent")
    monkeypatch.setattr(archive, "_storage_options", lambda mirror: {})

    with pytest.raises(FileNotFoundError):
        archive.sync(dest_dir=dest, dry_run=True)

    start, end = seen[0]
    assert start == archive.start_date
    assert abs(end - pd.Timestamp.now("UTC").tz_localize(None)) < pd.Timedelta(
        minutes=1
    )


def test_dry_run_reports_a_recorded_mismatch_and_a_correction(hrrr, dest, monkeypatch):
    wrong, corrected = HRRR_DAY[1], HRRR_DAY[2]
    dest.mkdir(parents=True)
    for name in (wrong, corrected):
        (dest / name).write_bytes(b"not NOAA's")
    hrrr.archive.sync(dest_dir=dest, **DAY)
    hrrr.put(corrected, b"corrected by NOAA")
    monkeypatch.setattr(archives, "_md5_of_file", no_files)
    monkeypatch.setattr(hrrr.archive, "_download", no_files)

    result = hrrr.archive.sync(dest_dir=dest, dry_run=True, **DAY)

    assert result.mismatched == [dest / wrong]
    assert result.downloaded == [dest / corrected]


def test_read_manifest_skips_a_half_written_line_and_allows_spaces_in_paths(tmp_path):
    (tmp_path / "arlmet-manifest.tsv").write_text(
        f"{'a' * 32}\t{'b' * 32}\t10\t20\tfolder with space/file\n"
        f"{'c' * 32}\t{'d' * 32}\t30\n"  # cut off
    )

    assert _sync._read_manifest(tmp_path) == {
        "folder with space/file": _sync._Checked("a" * 32, 10, 20, "b" * 32)
    }


# ---------------------------------------------------------------------------
# A real ARL file on the mirror, read back
# ---------------------------------------------------------------------------

BLOCK = "20240718_00-05_hrrr"
GRID_BASE = np.arange(20 * 20, dtype=np.float32).reshape(20, 20)  # the source's cells


@pytest.fixture
def arl_mirror(tmp_path, monkeypatch):
    """A fake mirror holding one real ARL file, written by ``File``, as the 00-05 block."""
    source = tmp_path / "source.arl"
    write_subset_source(source)
    mirror = FakeMirror(
        tmp_path / "noaa", HRRRArchive(), monkeypatch, DAY["start"], DAY["start"]
    )
    mirror.put(BLOCK, source.read_bytes())
    return mirror


def test_fetch_with_a_bbox_crops_real_arl_bytes_from_the_mirror(arl_mirror, tmp_path):
    """The real download and the real ``extract_subset``, with only the URL faked."""
    bbox = (22.0, -8.0, 33.0, 3.0)
    [path] = arl_mirror.archive.fetch(
        DAY["start"], DAY["start"], dest_dir=tmp_path / "met", bbox=bbox, levels=[0, 2]
    )

    assert hidden_files(tmp_path / "met") == []  # the staged download is gone
    with File(tmp_path / "source.arl") as source:
        window = source.grid.window_from_bbox(bbox)
    rows, cols = (
        slice(window.y_start, window.y_stop),
        slice(window.x_start, window.x_stop),
    )
    with File(path) as met:
        assert (met.grid.nx, met.grid.ny) == (12, 12)
        assert met.vertical_axis.levels.tolist() == [0.0, 2000.0]
        assert met.times == [
            pd.Timestamp("2024-07-18 00:00"),
            pd.Timestamp("2024-07-18 03:00"),
        ]
        for time, (surface, wind) in zip(
            met.times, [(1000.0, -5.0), (1001.0, -4.0)], strict=True
        ):
            for key, base in [((0, "PRSS"), surface), ((1, "UWND"), wind)]:
                precision = met[time][key].header.precision
                np.testing.assert_allclose(
                    met[time][key].read(), base + GRID_BASE[rows, cols], atol=precision
                )
    ds = open_dataset(path)
    assert set(ds.data_vars) == {"PRSS", "UWND"}
    assert ds.sizes["lon"] == ds.sizes["lat"] == 12


def test_sync_downloads_an_arl_file_that_reads_back(arl_mirror, tmp_path):
    dest = tmp_path / "local"
    result = arl_mirror.archive.sync(
        dest_dir=dest, start=DAY["start"], end=DAY["start"]
    )

    [path] = result.downloaded
    assert path == dest / "2024" / "07" / BLOCK
    with File(path) as met:
        assert (met.grid.nx, met.grid.ny) == (20, 20)
        assert met.vertical_axis.levels.tolist() == [0.0, 1000.0, 2000.0]
        for time, (surface, temp, wind) in zip(
            met.times, [(1000.0, 280.0, -5.0), (1001.0, 281.0, -4.0)], strict=True
        ):
            for key, base in [
                ((0, "PRSS"), surface),
                ((1, "TEMP"), temp),
                ((2, "UWND"), wind),
            ]:
                precision = met[time][key].header.precision
                np.testing.assert_allclose(
                    met[time][key].read(), base + GRID_BASE, atol=precision
                )
