"""
One download of a file at a time across threads, processes and nodes.

:meth:`arlmet.archives.Archive.fetch` holds :func:`_fetch_turn` while it
downloads a file; other callers wait for the file or take over a stalled one.
"""

from __future__ import annotations

import logging
import os
import random
import re
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from arlmet._io import make_lock

logger = logging.getLogger(__name__)

#: A caller waiting on another's download of a file looks every ``_FETCH_POLL``
#: seconds. If nothing has changed for ``_FETCH_STALL`` seconds (up to a fifth
#: longer, at random, so that waiters do not all act at once) it takes over. The
#: limit must outlast what a download can look like while it is alive: another
#: NFS client sees a file's size up to a minute late, and a slow network or a busy
#: node can add as long again.
_FETCH_POLL = 2.0
_FETCH_STALL = 300.0


def _temp_sizes(dest: Path) -> dict[str, int]:
    """
    Return the size of each temp file a fetch of *dest* is writing, by name.

    Temp files can be nested (``partial_path`` of a temp file, as a crop's
    download is), which adds dots in front and parts behind.
    """
    pattern = re.compile(
        rf"\.+{re.escape(dest.name)}(\.[0-9a-f]{{12}}\.partial)+", flags=re.ASCII
    )
    sizes = {}
    with os.scandir(dest.parent) as entries:
        for entry in entries:
            if pattern.fullmatch(entry.name):
                with suppress(OSError):  # it was renamed or removed just now
                    sizes[entry.name] = os.stat(entry.path).st_size
    return sizes


@contextmanager
def _fetch_turn(dest: Path, *, overwrite: bool) -> Iterator[bool]:
    """
    Yield whether this caller must download *dest*; one caller per file does.

    The first caller makes the lock folder ``.<name>.lock``. The others wait for
    *dest*, watching the lock and the temp files of the download, which grow while
    it runs (and while it crops). A lock with nothing changing for the stall
    limit belongs to a caller that died or whose download hung: remove it, try
    for it again, and once *dest* is there remove the temp files that stood still.

    Two waiters can do this at once, and a caller can be taken for dead while it
    is only paused. Either costs a second download and nothing else: each copy
    has its own temp file, and :meth:`arlmet.archives.Archive.fetch` keeps the
    first to finish. Time is measured on this caller's own clock, so no two clocks
    have to agree.
    """
    lock = dest.with_name(f".{dest.name}.lock")
    limit = _FETCH_STALL * random.uniform(1, 1.2)
    seen, since = None, time.monotonic()
    dead: list[str] = []
    try:
        while overwrite or not dest.exists():
            if make_lock(lock):
                try:
                    # Another caller may have finished before we made the lock.
                    yield overwrite or not dest.exists()
                finally:
                    shutil.rmtree(lock, ignore_errors=True)
                return
            sizes = _temp_sizes(dest)
            with suppress(OSError):  # the lock went while we looked: try for it
                now = (lock.stat().st_ino, sum(sizes.values()))
                if seen is None:
                    logger.info("Waiting for another caller's %s", dest.name)
                if now != seen:
                    seen, since = now, time.monotonic()
                elif time.monotonic() - since > limit:
                    logger.warning("No progress on %s; taking it over", dest.name)
                    dead = list(sizes)
                    shutil.rmtree(lock, ignore_errors=True)
                    since = time.monotonic()
                    continue
            time.sleep(_FETCH_POLL)
        yield False
    finally:
        if dest.exists():
            for name in dead:
                with suppress(OSError):
                    dest.with_name(name).unlink()
