.. _syncing:

Mirroring an Archive
====================

:doc:`/guides/downloading` gets the files for a time range with ``fetch()``.
:meth:`~arlmet.archives.Archive.sync` keeps a whole folder complete and
checked, so a daily job can replace a mirroring tool such as ``lftp mirror``.
It needs the same ``pip install "arlmet[archives]"``, and its examples are shown
but not run when the docs are built.

.. code-block:: python

   from arlmet.archives import HRRRArchive

   result = HRRRArchive().sync(dest_dir="/data/hrrr")
   result.downloaded   # files fetched this run
   result.mismatched   # local files whose MD5 differs from NOAA's: reported, left alone

NOAA publishes ``listing.md5.txt``, one ``md5  name`` line per file, at the top
of every product on the S3 and FTP mirrors, and rewrites it when a new file is
complete and when NOAA corrects one. ``sync()`` reads it and, for each file in
the archive's range:

- **No local copy:** downloads it to a hidden ``.partial`` file, computes its
  MD5 as it streams, and renames it into place only if it matches NOAA's.
  Otherwise it deletes it and lists the file in ``result.failed``.
- **A copy the manifest records as NOAA's:** does nothing, and does not read the
  file.
- **A copy the manifest records as differing from NOAA's:** lists it in
  ``result.mismatched``, without reading it, and leaves it alone. It stays
  there on every run until NOAA's file changes.
- **A copy NOAA has corrected** (NOAA's MD5 is not the one recorded when the
  copy was checked): downloads it again the same way and replaces it where it
  is, whether the old copy matched or not.
- **A copy the manifest does not list** (a folder filled another way), **or
  whose size or modification time changed since it was recorded:** computes its
  MD5 and records it. If it is NOAA's it is in ``result.adopted``; if not, in
  ``result.mismatched``, and left alone.

Nothing is deleted. Files NOAA does not list, including the ``name~date~``
backups ``lftp`` leaves, are not touched.

The folder is the product's own (for HRRR, the one that holds ``2024/07/...``),
and new files go where :meth:`~arlmet.archives.Archive.paths_for_range` puts
them. A local copy is found by its *name*, anywhere under the folder, so a
folder in another layout (all the HRRR v1 files in one folder, say) is
checked and recorded, never downloaded again. If a name has several copies, the
one at the archive's own path is used, else the first by path; folders whose
names start with a dot are not searched. A file NOAA lists that the archive has
no path for (another NAMS domain, say) is skipped. Run ``dry_run=True`` first on
a folder you care about: it reads nothing and writes nothing, and
``result.downloaded`` shows what a real run would fetch.

.. code-block:: python

   # Which files would be fetched, without reading or writing anything?
   result = HRRRArchive().sync(dest_dir="/data/hrrr", dry_run=True)
   len(result.downloaded), len(result.adopted)

   # Only part of the archive
   HRRRArchive().sync("2024-07-01", "2024-07-31", dest_dir="/data/hrrr")

The manifest
------------

``arlmet-manifest.tsv`` in the folder keeps apart what each local file is and
what NOAA's copy was when it was checked, as ``rsync`` does with its file
list. It is a plain text file with one line per file and five fields separated
by tabs: the local file's MD5, NOAA's MD5 when it was checked, the file's size in
bytes, its modification time in nanoseconds, and its path relative to the folder
(last, so it may contain spaces). For example (tabs shown as spaces):

.. code-block:: text

   0f4c...e2a1   0f4c...e2a1   3377102848   1718150400000000000   2024/07/20240718_00-05_hrrr

A run reads a file only if it is not in the manifest or its size or modification
time differ from the line, and then updates the line. A file whose MD5 differs
from NOAA's is recorded too, so it is reported on every run without being read;
it is replaced only when NOAA's MD5 changes. To have a file checked again,
delete its line. The manifest is written as the run goes, so a run that is
killed keeps what it checked (the first run over a big mirror reads every file
once, which takes a while).

One run at a time
-----------------

A folder ``.arlmet-sync.lock`` made with ``mkdir`` (which is atomic also on
NFS, where a ``flock`` may not be seen by another host) stops a second run
with a ``RuntimeError`` naming the host and start time of the first. It is
removed at the end of a run, also after an error. A run that is killed without
a chance to clean up (``kill -9``, a lost node, a scheduler's time limit)
leaves it. The next run watches the lock, the manifest and the ``.partial``
files: while any of them changes, a sync is running and it raises; once
nothing has changed for 5 minutes, it removes the lock and goes on, as
``fetch`` does with its own lock.

A file that cannot be fetched, or whose download does not match NOAA's MD5, is
logged and listed in ``result.failed``, and the run goes on; the next run tries
it again. Turn on logging (``logging.basicConfig(level=logging.INFO)``) to see
each file as it is fetched.

Choose a mirror
---------------

``mirror=`` is as for ``fetch()``: ``"s3"`` (the default) or ``"ftp"``, which
both hold NOAA's ``listing.md5.txt``, or ``"http"``, which reads the list and the
files from NOAA's READY web archive (``https://www.ready.noaa.gov/data/archives``)
by the same paths. If that server does not have the list at its path, ``sync``
stops with the error fsspec raises, before it reads or writes anything in the
folder.
