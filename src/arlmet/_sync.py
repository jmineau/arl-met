"""
What :meth:`arlmet.archives.Archive.sync` needs to keep a mirror in step.

NOAA's MD5 lists and the MD5 of a file, the manifest of what was checked, the
list of local files, the lock that stops a second sync, and ``sync_files``,
which brings a folder in step once the list is read and the lock held.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, NamedTuple

from typing_extensions import override

from arlmet._io import atomic_output, make_lock, wait_for_lock

if TYPE_CHECKING:
    from arlmet.archives import Archive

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
    the stall limit, the holder is dead: the lock is removed and taken.
    """
    lock = root / _LOCK_NAME
    first = None

    def progress() -> tuple[object, ...]:
        """Return what changes while a sync runs; raise once it has changed."""
        nonlocal first
        now = _progress(root, lock)
        if first is not None and now != first:
            try:
                owner = (lock / "owner").read_text(encoding="utf-8").strip()
            except OSError:
                owner = "owner unknown"
            raise RuntimeError(f"Another sync holds the lock {lock} ({owner}).")
        first = now
        return now

    while not make_lock(lock):
        wait_for_lock(lock, progress)
    try:
        yield
    finally:
        shutil.rmtree(lock, ignore_errors=True)


@dataclass
class SyncResult:
    """
    What :meth:`Archive.sync` did, as lists of local file paths.

    Attributes
    ----------
    downloaded : list[pathlib.Path]
        Files fetched this run and checked against NOAA's MD5: the ones
        missing locally and the ones NOAA has corrected since they were
        checked (replaced in place).
    adopted : list[pathlib.Path]
        Files already in the folder that were read this run (new to the
        manifest, or changed since it recorded them) and whose MD5 is NOAA's.
    unchanged : list[pathlib.Path]
        Files the manifest records as NOAA's, with the size and modification
        time it recorded: not read.
    mismatched : list[pathlib.Path]
        Files already in the folder whose MD5 is not NOAA's (or that cannot
        be read). Reported on every run, from the manifest without reading
        them, and left alone until NOAA's file changes.
    failed : list[pathlib.Path]
        Files that could not be fetched or whose download did not match
        NOAA's MD5. Nothing is left under these paths but what was there
        before (the reason is logged).
    dry_run : bool
        True when nothing was changed. ``downloaded`` then lists what a real
        run would fetch, and ``adopted`` the files it would read and check;
        ``mismatched`` and ``failed`` are empty.

    Examples
    --------
    >>> from arlmet.archives import SyncResult
    >>> SyncResult(dry_run=True)
    SyncResult(downloaded=0, adopted=0, unchanged=0, mismatched=0, failed=0, dry_run=True)
    """

    downloaded: list[Path] = field(default_factory=list)
    adopted: list[Path] = field(default_factory=list)
    unchanged: list[Path] = field(default_factory=list)
    mismatched: list[Path] = field(default_factory=list)
    failed: list[Path] = field(default_factory=list)
    dry_run: bool = False

    @override
    def __repr__(self) -> str:
        counts = ", ".join(
            f"{name}={len(getattr(self, name))}"
            for name in ("downloaded", "adopted", "unchanged", "mismatched", "failed")
        )
        return f"SyncResult({counts}, dry_run={self.dry_run})"


def sync_files(
    archive: Archive,
    dest_dir: Path,
    paths: Mapping[str, str],
    listing: Mapping[str, str],
    product: str,
    mirror: str,
    *,
    dry_run: bool,
) -> SyncResult:
    """
    Do the work of :meth:`arlmet.archives.Archive.sync` once the list is read and the lock held.

    *paths* maps a file name to its archive path (in time order) and
    *listing* maps a file name to NOAA's MD5.
    """
    local = _local_files(dest_dir)
    manifest = _read_manifest(dest_dir)
    present = {rel for rels in local.values() for rel in rels}
    result = SyncResult(dry_run=dry_run)
    opts = archive._storage_options(mirror)

    for name, archive_path in paths.items():
        expected = listing.get(name)
        if expected is None:
            continue  # not in NOAA's list (yet): not ours to touch
        own = Path(archive_path).relative_to(product).as_posix()
        copies = local.get(name, [])
        rel = own if own in copies else (copies[0] if copies else None)

        if rel is not None:
            path = dest_dir / rel
            try:
                stat = path.stat()
            except OSError as err:  # a broken link
                logger.warning("Cannot read %s: %s", path, err)
                result.mismatched.append(path)
                continue
            recorded = manifest.get(rel)
            # The file is read only if it is new to the manifest or has changed
            # (size or modification time) since the manifest recorded it.
            if recorded is not None and (recorded.size, recorded.mtime_ns) == (
                stat.st_size,
                stat.st_mtime_ns,
            ):
                must_read = False
                md5, noaa_before = recorded.md5, recorded.noaa_md5
            elif dry_run:
                result.adopted.append(path)  # a real run would read and check it
                continue
            else:
                must_read = True
                try:
                    md5 = _md5_of_file(path)
                except OSError as err:
                    logger.warning("Cannot read %s: %s", path, err)
                    result.mismatched.append(path)
                    continue
                noaa_before = expected if recorded is None else recorded.noaa_md5

            if md5 == expected or noaa_before == expected:
                # NOAA's file is the one checked (or a better copy is in place);
                # the local file either is it or differs and stays as it is.
                checked = _Checked(md5, stat.st_size, stat.st_mtime_ns, expected)
                if checked != recorded and not dry_run:
                    manifest[rel] = checked
                    _append_manifest(dest_dir, rel, checked)
                if md5 != expected:
                    logger.warning(
                        "%s has MD5 %s, NOAA lists %s; left alone",
                        path,
                        md5,
                        expected,
                    )
                    result.mismatched.append(path)
                elif must_read:
                    result.adopted.append(path)
                else:
                    result.unchanged.append(path)
                continue
            # else: NOAA's MD5 is not the one recorded: NOAA corrected the file.
            if must_read:  # keep what we learned about the local file
                manifest[rel] = _Checked(
                    md5, stat.st_size, stat.st_mtime_ns, noaa_before
                )
                _append_manifest(dest_dir, rel, manifest[rel])

        # Missing, or NOAA has corrected it since the manifest recorded it.
        rel = own if rel is None else rel
        target = dest_dir / rel
        if dry_run:
            result.downloaded.append(target)
            continue
        url = archive._url(archive_path, mirror)
        logger.info("Fetching %s → %s", url, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            archive._download(url, target, opts, expected_md5=expected)
        except OSError as err:
            logger.warning("Could not fetch %s: %s", url, err)
            result.failed.append(target)
            continue
        stat = target.stat()
        manifest[rel] = _Checked(expected, stat.st_size, stat.st_mtime_ns, expected)
        present.add(rel)
        _append_manifest(dest_dir, rel, manifest[rel])
        result.downloaded.append(target)

    if not dry_run:
        _write_manifest(dest_dir, manifest, keep=present)
    logger.info("Synced %s: %r", dest_dir, result)
    return result
