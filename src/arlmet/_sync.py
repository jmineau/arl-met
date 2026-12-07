"""
What :meth:`arlmet.archives.Archive.sync` needs to keep a mirror in step.

NOAA's MD5 lists and the MD5 of a file, the manifest of what was checked, the
list of local files, and the lock that stops a second sync.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import shutil
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, NamedTuple

from arlmet import _download
from arlmet._io import atomic_output, make_lock

logger = logging.getLogger(__name__)

#: What ``sync`` knows about each local file, in the mirror's top folder.
_MANIFEST_NAME = "arlmet-manifest.tsv"
#: The folder ``sync`` makes (``mkdir`` is atomic on NFS) while it runs.
_LOCK_NAME = ".arlmet-sync.lock"

_MD5_LINE = re.compile(r"^([0-9a-fA-F]{32}) [ *](.+)$")


def _parse_md5_lines(text: str) -> dict[str, str]:
    """
    Return ``{name: md5}`` from ``md5sum`` output (``md5  name`` per line).

    Lines in any other form (a blank line, a half-written last line) are
    skipped. A name that appears twice keeps its last line.
    """
    entries: dict[str, str] = {}
    for line in text.splitlines():
        match = _MD5_LINE.match(line)
        if match:
            entries[match.group(2)] = match.group(1).lower()
    return entries


def _md5_of_file(path: Path) -> str:
    """Return the MD5 hex digest of the file at *path* (read in blocks)."""
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False))
    return digest.hexdigest()


class _HashingWriter:
    """Wrap a binary file so the MD5 of everything written to it is kept."""

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        self.md5 = hashlib.md5(usedforsecurity=False)

    def write(self, data: bytes) -> int:
        """Hash *data*, then write it."""
        self.md5.update(data)
        return self._file.write(data)


class _ChecksumError(OSError):
    """A download whose MD5 is not the one NOAA lists."""


def _raise(error: OSError) -> None:
    """``os.walk`` ignores errors unless told otherwise; a folder it cannot read must stop ``sync``."""
    raise error


def _local_files(root: Path) -> dict[str, list[str]]:
    """
    Return every file under *root* as ``{file name: [relative paths]}``.

    Hidden files and folders (``.partial`` files, the lock) and the manifest
    are left out; links to folders are followed. A folder that cannot be read
    raises, since a file missed here would be downloaded again. The paths of
    a name are sorted and use ``/``.
    """
    found: dict[str, list[str]] = {}
    if not root.is_dir():
        return found
    for folder, dirs, files in os.walk(root, followlinks=True, onerror=_raise):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith(".") or name == _MANIFEST_NAME:
                continue
            rel = (Path(folder) / name).relative_to(root).as_posix()
            found.setdefault(name, []).append(rel)
    for rels in found.values():
        rels.sort()
    return found


class _Checked(NamedTuple):
    """What ``sync`` recorded about one local file when it last looked at it."""

    md5: str  #: the file's own MD5
    size: int  #: its size in bytes, as it was then
    mtime_ns: int  #: its modification time in nanoseconds, as it was then
    noaa_md5: str  #: the MD5 NOAA listed for it then

    def line(self, rel: str) -> str:
        """Return the manifest line: ``md5 TAB noaa_md5 TAB size TAB mtime_ns TAB path``."""
        return f"{self.md5}\t{self.noaa_md5}\t{self.size}\t{self.mtime_ns}\t{rel}\n"


def _read_manifest(root: Path) -> dict[str, _Checked]:
    """
    Return ``{relative path: what was recorded}`` from the manifest of *root*.

    Lines that do not have the five tab-separated fields (such as a half-written
    last line) are skipped. A path that appears twice keeps its last line.
    """
    path = root / _MANIFEST_NAME
    entries: dict[str, _Checked] = {}
    if not path.is_file():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t", 4)
        if len(fields) != 5 or not fields[2].isdigit() or not fields[3].isdigit():
            continue
        md5, noaa_md5, size, mtime_ns, rel = fields
        entries[rel] = _Checked(md5, int(size), int(mtime_ns), noaa_md5)
    return entries


def _append_manifest(root: Path, rel: str, checked: _Checked) -> None:
    """Add one line to the manifest, so a killed run keeps its progress."""
    with open(root / _MANIFEST_NAME, "a", encoding="utf-8") as f:
        f.write(checked.line(rel))


def _write_manifest(
    root: Path, manifest: Mapping[str, _Checked], keep: set[str]
) -> None:
    """Rewrite the manifest sorted by path, with only the files in *keep*."""
    with (
        atomic_output(root / _MANIFEST_NAME) as tmp,
        open(tmp, "w", encoding="utf-8") as f,
    ):
        for rel in sorted(manifest):
            if rel in keep:
                f.write(manifest[rel].line(rel))


def _progress(root: Path, lock: Path) -> tuple[object, ...]:
    """
    Return what changes while a sync runs.

    That is the lock, the manifest and the sizes of the ``.partial`` files under
    *root* (folders whose names start with a dot are not searched).
    """
    manifest = root / _MANIFEST_NAME
    stat = manifest.stat() if manifest.exists() else None
    partials = {}
    for folder, subfolders, names in os.walk(root):
        subfolders[:] = [d for d in subfolders if not d.startswith(".")]
        for name in names:
            if name.endswith(".partial"):
                with suppress(OSError):  # renamed or removed just now
                    partials[os.path.join(folder, name)] = os.stat(
                        os.path.join(folder, name)
                    ).st_size
    return (
        lock.stat().st_ino,
        stat and (stat.st_size, stat.st_mtime_ns),
        sorted(partials.items()),
    )


@contextmanager
def _sync_lock(root: Path) -> Iterator[None]:
    """
    Hold the lock folder of *root* while a sync runs.

    It is removed on the way out, also after an error. A run killed without a
    chance to do that leaves the folder, so a caller that finds it watches the
    lock, the manifest and the ``.partial`` files, as a fetch watches its lock.
    If any changes, a sync is running and this one raises. If nothing changes for
    the fetch stall limit, the holder is dead: the lock is removed and taken.
    Time is measured on this caller's own clock.
    """
    lock = root / _LOCK_NAME
    limit = _download._FETCH_STALL * random.uniform(1, 1.2)
    seen, since = None, time.monotonic()
    while not make_lock(lock):
        with suppress(OSError):  # the lock went while we looked: try for it
            now = _progress(root, lock)
            if seen is not None and now != seen:
                try:
                    owner = (lock / "owner").read_text(encoding="utf-8").strip()
                except OSError:
                    owner = "owner unknown"
                raise RuntimeError(f"Another sync holds the lock {lock} ({owner}).")
            seen = now
            if time.monotonic() - since > limit:
                logger.warning("No progress on %s; taking it over", lock)
                shutil.rmtree(lock, ignore_errors=True)
                since = time.monotonic()
                continue
        time.sleep(_download._FETCH_POLL)
    try:
        yield
    finally:
        shutil.rmtree(lock, ignore_errors=True)
