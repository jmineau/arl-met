"""Safe output-path helpers shared by the ARL writers, and the lock folder."""

from __future__ import annotations

import contextlib
import os
import secrets
import socket
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path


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
