.. py:currentmodule:: lsst_survey_sim

.. _installation:

############
Installation
############

``lsst_survey_sim`` depends on ``ts_fbs_utils``, which is not packaged outside
the lsst-ts conda channel, and on the scheduler configurations in
``ts_config_scheduler``, which are only available through git.

pip install from GitHub
=======================

This gets the versions of ``ts_fbs_utils`` and ``rubin_scheduler`` pinned in
``pyproject.toml``, which should match what is in use at the summit. It is the
best option for command-line simulations.

.. code-block:: bash

    pip install git+https://github.com/lsst-sims/lsst_survey_sim
    scheduler_download_data --update

See the data download instructions for
`rubin_scheduler <https://rubin-scheduler.lsst.io/data-download.html#data-download>`_
and `rubin_sim <https://rubin-sim.lsst.io/data-download.html#data-download>`_
for setting ``$RUBIN_SIM_DATA_DIR``.

git clone (RSP, notebooks)
==========================

In the RSP, or to use the notebooks in ``notebooks/``, a clone works better:

.. code-block:: bash

    git clone git@github.com:/lsst-sims/lsst_survey_sim.git
    cd lsst_survey_sim
    pip install -e . --no-deps --no-build-isolation

At the USDF RSP, point at the shared data:

.. code-block:: python

    os.environ["RUBIN_SIM_DATA_DIR"] = "/sdf/data/rubin/shared/rubin_sim_data"

The only required package not provided in the RSP is ``ts_fbs_utils``.
Installing its ``develop`` branch is usually safe for new simulations, but
compare with the version pinned in ``pyproject.toml``:

.. code-block:: bash

    pip install --user git+https://github.com/lsst-ts/ts_fbs_utils

or clone it and ``pip install -e . --no-deps --no-build-isolation``.

The RSP's ``rubin_scheduler`` may not match the summit. This is usually fine;
an editable ``rubin_scheduler`` install is also possible. Starting from a
scheduler snapshot is the case most likely to fail with a mismatched version.

Scheduler configuration
=======================

The FBS configurations live in
`ts_config_scheduler <https://github.com/lsst-ts/ts_config_scheduler>`_.
`~lsst_survey_sim.simulate_lsst.get_config_repo` clones it and checks out a
given commit, or clone it yourself:

.. code-block:: bash

    git clone git@github.com:lsst-ts/ts_config_scheduler.git

The tip of ``develop`` is usually fine; a temporary run branch is sometimes
deployed for patches during the night, and
`~lsst_survey_sim.simulate_lsst.get_summit_versions` reports the commit that
was in use.

Data access
===========

Fetching visits, summit versions, TMA settings and snapshots needs RSP
authorization: either run in an RSP, or create a
`USDF RSP token <https://rsp.lsst.io/guides/auth/creating-user-tokens.html>`_
and pass its file as ``tokenfile`` (with ``site="usdf"``). With
``tokenfile=None`` the ``ACCESS_TOKEN`` environment variable is used. ToO
alerts are only available from the base or summit EFD.
