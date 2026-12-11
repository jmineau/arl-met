arl-met
=======

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.22900754.svg
   :target: https://doi.org/10.5281/zenodo.22900754
   :alt: DOI

Read and analyze ARL meteorological files.

arl-met reads, writes, subsets, and samples NOAA ARL meteorology files used by
HYSPLIT and STILT. The documentation is organized by task: start with the quick
start, move to the user guides for getting the data and working with it, and
then use the reference for the file format and the full object model.

.. raw:: html

    <div class="arlmet-card-grid">
       <a class="arlmet-card" href="getting_started/index.html">
          <div class="arlmet-card__eyebrow">Getting Started</div>
          <h2 class="arlmet-card__title">Install arl-met and open your first ARL file</h2>
          <p class="arlmet-card__body">Start with installation, the quickstart workflow, and the shortest path from file on disk to xarray dataset.</p>
       </a>
       <a class="arlmet-card" href="guides/index.html">
          <div class="arlmet-card__eyebrow">User Guides</div>
          <h2 class="arlmet-card__title">Download, crop, sample, and write ARL data</h2>
          <p class="arlmet-card__body">Use task-focused guides for NOAA archive downloads and mirrors, converting other models' output, finding files, cropping, point sampling, vertical coordinates, joining and checking files, and reading and writing records.</p>
       </a>
       <a class="arlmet-card" href="reference/index.html">
          <div class="arlmet-card__eyebrow">Reference</div>
          <h2 class="arlmet-card__title">The ARL format and the full API</h2>
          <p class="arlmet-card__body">Read how an ARL file is laid out on disk and how arl-met follows HYSPLIT, then the grouped API reference for top-level I/O, the low-level file model, metadata classes, and archive source objects.</p>
       </a>
    </div>

.. toctree::
   :hidden:
   :maxdepth: 2

   getting_started/index
   guides/index
   tutorials/index
   reference/index
   development/index

Development
-----------

See :doc:`/development/contributing` for contribution guidance and :doc:`/development/development` for
notes on arl-met's internals.

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
