"""Safe output-path helpers shared by the ARL writers, and the lock folder."""

from __future__ import annotations

import contextlib
import logging
import os
import random
import secrets
import shutil
import socket
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

#: A caller waiting on another's lock looks every ``POLL`` seconds. If nothing
#: has changed for ``STALL`` seconds (up to a fifth longer, at random, so that
#: waiters do not all act at once) it takes the lock over. The limit must outlast
#: what a live holder can look like: another NFS client sees a file's size up to
#: a minute late, a slow network or a busy node can add as long again, and a
#: catalog build saves its cache about every 80 seconds on a busy filesystem.
POLL = 2.0
STALL = 300.0


def reject_same_file(
    path: str | os.PathLike[str], dest: str | os.PathLike[str]
) -> None:
    """
    Raise if the output ``dest`` is the same file as the input ``path``.

    Writing over the file being read truncates it before its records are read,
    destroying it. Symlinks and hard links to the input are caught too.
    """
    path, dest = Path(path), Path(dest)
    same = path.resolve() == dest.resolve()
    if not same and path.exists() and dest.exists():
        same = os.path.samefile(path, dest)
    if same:
        raise ValueError(
            f"dest {dest} is the same file as the input {path}; "
            "write to a new path instead."
        )


def partial_path(dest: Path) -> Path:
    """
    Return a unique hidden temp path next to *dest*, ``.<name>.<12 hex>.partial``.

    The random part keeps concurrent writers of one file apart, and a fetch's
    lock watches temp files by this pattern (``_download._temp_sizes``).
    """
    # A random name rather than tempfile.mkstemp: mkstemp creates the file with
    # mode 0600, which would strip group read from outputs in shared
    # directories. The writer creates this file normally, honoring the umask.
    return dest.with_name(f".{dest.name}.{secrets.token_hex(6)}.partial")


@contextlib.contextmanager
def atomic_output(dest: str | os.PathLike[str]) -> Iterator[Path]:
    """
    Yield a temporary path that replaces ``dest`` only on success.

    The temporary file sits next to ``dest`` (so the final
    ``os.replace`` is an atomic rename on the same filesystem) and is removed
    if the ``with`` block raises. An interrupted write therefore never leaves a
    truncated file under the final name, which a later run could mistake for a
    finished output.
    """
    dest = Path(dest)
    # Checked here, before any work, so the error names dest and not the
    # temporary file the rename would fail on.
    if dest.is_dir():
        raise IsADirectoryError(f"dest {str(dest)!r} is a directory; give a file name.")
    if not dest.parent.is_dir():
        raise FileNotFoundError(
            f"The folder of dest {str(dest)!r} does not exist: {str(dest.parent)!r}."
        )
    tmp_path = partial_path(dest)
    try:
        yield tmp_path
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def make_lock(lock: Path) -> bool:
    """
    Make the lock folder *lock* and return True, or False if it is already there.

    ``mkdir`` is atomic, also on NFS, where a ``flock`` may not be seen by
    another host. The folder holds a file naming the host, process and start
    time. A caller killed without a chance to clean up (``kill -9``, a lost
    node) leaves it behind.
    """
    try:
        lock.mkdir()
    except FileExistsError:
        return False
    started = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    # The note only helps a person; the folder is the lock.
    with contextlib.suppress(OSError):
        (lock / "owner").write_text(
            f"host {socket.gethostname()}, process {os.getpid()}, started {started}\n",
            encoding="utf-8",
        )
    return True


def wait_for_lock(lock: Path, progress: Callable[[], object]) -> bool:
    """
    Wait while another caller holds *lock*; return True if this one took it over.

    It returns False once the lock is gone, or once ``progress()`` returns None
    (nothing left to wait for). The lock and what ``progress()`` returns are
    looked at every ``POLL`` seconds; if neither changes for the stall limit,
    the holder died or hung, and the lock is removed so the caller can make it
    again. An ``OSError`` from ``progress()`` counts as no change. Two waiters can do this at once, and a holder that is only paused can
    be taken for dead: the callers must allow for both. Time is measured on this
    caller's own clock, so no two clocks have to agree.
    """
    limit = STALL * random.uniform(1, 1.2)
    seen, since = None, time.monotonic()
    while True:
        try:
            held = lock.stat().st_ino
        except OSError:  # the lock went while we looked: try for it
            return False
        try:
            now = progress()
        except OSError:  # could not look: no change, so the stall rule still applies
            now = seen[1] if seen else ()
        if now is None:
            return False
        if (held, now) != seen:
            seen, since = (held, now), time.monotonic()
        elif time.monotonic() - since > limit:
            logger.warning("No progress on %s; taking it over", lock)
            shutil.rmtree(lock, ignore_errors=True)
            return True
        time.sleep(POLL)
