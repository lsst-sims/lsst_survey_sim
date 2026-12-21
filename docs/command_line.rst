.. py:currentmodule:: lsst_survey_sim.simulate_lsst

.. _command_line:

##################
Command-line tools
##################

Installing ``lsst_survey_sim`` provides these commands. Run any of them with
``--help`` for the full list of options. Commands that query data services
take the path of a USDF RSP token file and ``--site`` (``usdf``,
``usdf-dev`` or ``summit``).

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Command
     - What it does
   * - ``fetch_lsst_visits``
     - Query the ConsDB for completed LSST visits before a ``day_obs`` and
       write them to an opsim sqlite file.
   * - ``make_lsst_scheduler``
     - Find the ``ts_config_scheduler`` version in use at the summit on
       ``day_obs``, clone it, build the scheduler (with previous visits from
       ``--opsim``) and pickle it.
   * - ``make_auxtel_scheduler``
     - The same for the AuxTel scheduler.
   * - ``make_model_observatory``
     - Build a model observatory matching the summit on ``day_obs`` and
       pickle it.
   * - ``make_band_scheduler``
     - Pickle the band (filter swap) scheduler.
   * - ``run_lsst_sim``
     - Run a simulation from pickled scheduler and observatory files.
   * - ``fit_slew_scatter``
     - Fit the :ref:`slew_scatter` to a visit parquet file.

Running a simulation from the command line
==========================================

The commands split the setup into pieces that can be built once and reused,
which is how the nightly prenight simulations run:

.. code-block:: bash

    DAYOBS=20261220
    TOKEN=~/.lsst/usdf_access_token

    # Visits so far (before DAYOBS) and the scheduler that ingests them
    fetch_lsst_visits opsim.db $DAYOBS $TOKEN
    make_lsst_scheduler scheduler.p $DAYOBS $TOKEN --opsim opsim.db

    # Model observatory matching tonight's TMA settings
    make_model_observatory observatory.p $DAYOBS $TOKEN

    # Simulate one night; writes sim_$DAYOBS.db (previous + simulated visits)
    run_lsst_sim scheduler.p observatory.p opsim.db $DAYOBS 1 sim_$DAYOBS

Options worth knowing:

``make_lsst_scheduler`` / ``make_auxtel_scheduler``
    ``--opsim`` previous visits to load; ``--clone_path`` where to clone
    ``ts_config_scheduler`` (default ``ts_config_scheduler``);
    ``--config_version`` a branch or commit to use instead of the one in use
    at the summit. The configuration script used is printed as
    ``SCHEDULER_CONFIG:``.

``make_model_observatory``
    ``--nside`` (default 32); ``--include-downtime`` to add scheduled and
    unscheduled downtime (off by default, as suits prenight simulations);
    ``--seeing`` a fixed seeing value (default: the seeing model). Clouds are
    never added.

``run_lsst_sim``
    Positional arguments: scheduler pickle, observatory pickle, initial opsim
    database (or ``""``), start ``day_obs``, number of nights, run name.
    ``--delay`` start this many minutes after -12 degree sunset;
    ``--anom_overhead_scale`` / ``--anom_overhead_scatter`` /
    ``--anom_overhead_seed`` add randomized slew overhead through
    `rubin_sim.sim_archive.prenight.AnomalousOverheadFunc`;
    ``--keep_rewards`` record rewards. With ``--results DIR`` the output is
    written as a ``rubin_sim`` sim-archive directory (with ``--tags``,
    ``--label`` and ``--telescope`` metadata) instead of ``<run_name>.db``.

``fetch_lsst_visits`` writes an empty table if there are no visits yet.
`summit_database_cli` (not installed as a command) writes the visits up to
and including today in the format the summit scheduler database expects.

Nightly prenight simulations
============================

The SLURM batch scripts in ``batch/`` run the prenight simulations every day
at the USDF: ``run_prenight_sims.sh`` (Simonyi, several variants per night:
nominal, delayed start, anomalous overhead, good and poor seeing),
``run_auxtel_prenight_sims.sh`` (AuxTel) and ``cleanup_prenight.sh`` (disk
space). They archive results to S3, record metadata, update the prenight
index used by schedview and Times Square, and report status to Sasquatch.
To simulate a specific night:

.. code-block:: bash

    DAYOBS=20260715 sbatch run_prenight_sims.sh

Prerequisites, the cron gate files, key paths and monitoring are described
in ``batch/README.txt`` and ``batch/design.md``.
