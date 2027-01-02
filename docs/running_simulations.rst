.. py:currentmodule:: lsst_survey_sim.simulate_lsst

.. _running_simulations:

###################
Running simulations
###################

``lsst_survey_sim`` runs Feature Based Scheduler (FBS) simulations that start
from the current state of the LSST survey: the visits already acquired, the
scheduler configuration in use at the summit, the filters mounted and the
current telescope performance. Typical uses are prenight simulations (what
will the scheduler do tonight?) and progress evaluations (how will the survey
develop over the coming months?).

A complete, annotated example is ``notebooks/lsst_eval.ipynb`` (also run as
the prenight notebook in Times Square). The steps are summarized here.

Workflow
========

.. code-block:: python

    import rubin_nights.dayobs_utils as rn_dayobs
    from lsst_survey_sim import lsst_support, simulate_lsst

    day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.today_day_obs())
    sim_nights = 1

    # 1. Choose downtime / weather settings for this kind of run.
    flags = lsst_support.set_sim_flags(day_obs, sim_nights)

    # 2. Connect to data services (RSP token; see Installation).
    endpoints = simulate_lsst.get_endpoints(tokenfile=tokenfile, site="usdf")

    # 3. Previous visits, from the ConsDB, in opsim format.
    initial_opsim = simulate_lsst.fetch_previous_visits(
        flags["end_day_obs"], tokenfile=tokenfile, site="usdf"
    )

    # 4. The scheduler configuration that was in use at the summit.
    versions = simulate_lsst.get_summit_versions(day_obs, tokenfile=tokenfile)
    simulate_lsst.get_config_repo(versions["config_version"], clone_path="ts_config_scheduler")
    config = simulate_lsst.parse_config_yaml(
        "ts_config_scheduler",
        config_yaml_root=versions["config_yaml_root"],
        config_yaml=versions["config_yaml"],
    )

    # 5. Filter swaps, scheduler (with previous visits) and observatory.
    band_scheduler = simulate_lsst.setup_band_scheduler()
    scheduler, initial_opsim, nside = simulate_lsst.setup_scheduler(
        config_script_path=config["config_script_path"],
        config_ddf_script_path=config["config_ddf_script_path"],
        day_obs=day_obs,
        initial_opsim=initial_opsim,
    )
    observatory, survey_info = simulate_lsst.setup_observatory(
        day_obs=day_obs,
        nside=nside,
        add_downtime=flags["add_downtime"],
        add_clouds=flags["add_clouds"],
        real_downtime=flags["real_downtime"],
        downtime_start_day_obs=flags["downtime_start_day_obs"],
        initial_opsim=initial_opsim,
        tokenfile=tokenfile,
    )

    # 6. Run, then combine with the previous visits and save.
    #    (For a night already in progress, see "Starting a simulation
    #    within a night" below.)
    observations, scheduler, observatory, rewards, obs_rewards, survey_info = simulate_lsst.run_sim(
        scheduler, band_scheduler, observatory, survey_info, day_obs, sim_nights=sim_nights
    )
    visits = lsst_support.save_opsim(observatory, observations, initial_opsim, f"sim_{day_obs}.db")

Each step in more detail:

**Previous visits.** `fetch_previous_visits` queries the ConsDB for science
visits (``science_program`` in `SCIENCE_PROGRAMS`) from ``min_day_obs``
(default 20260629, the survey start) up to, but not including, the given
``day_obs``, and converts them to opsim format. Pass
the end of the simulation (``end_day_obs``) to also get visits already taken
on the night being simulated; `setup_scheduler` only ingests visits before
the simulation's ``day_obs``. Saving the result to disk (e.g. HDF5) avoids
repeating the query.

**Scheduler configuration.** `get_summit_versions` reads the summit
ScriptQueue (``telescope="simonyi"`` or ``"auxtel"``) at the start of
``day_obs`` and returns the ``ts_config_scheduler`` commit and configuration
yaml in use. For long simulations ``develop`` is a reasonable choice; for
short ones, use the summit commit so short-term changes are included.
`parse_config_yaml` finds the FBS configuration script and the DDF script in
the clone.

**Scheduler.** `setup_scheduler` runs the configuration script, generates the
pre-computed DDF sequences if needed, and adds the previous visits to the
scheduler. Pass a `~rubin_scheduler.scheduler.utils.SimTargetooServer` and the
band scheduler if ToO surveys need to be set up (see below). Alternatively,
`setup_scheduler_from_snapshot` starts from the most recent summit snapshot
before a given time (a "warm start"); this needs a ``rubin_scheduler``
version compatible with the summit.

**Band scheduler.** `setup_band_scheduler` returns a
`~rubin_scheduler.scheduler.schedulers.DateSwapBandScheduler` that tracks the
actual and planned summit filter swaps.

**Observatory.** `setup_observatory` builds the downtime model
(`lsst_survey_sim.lsst_support.survey_times`) and a
`~rubin_scheduler.scheduler.model_observatory.ModelObservatory` that matches
the summit TMA settings on ``day_obs`` (read from the EFD), or the
``baseline_v5.1``-like observatory with ``baseline_observatory=True``. See
:ref:`observatory_models`.

**Run.** `run_sim` runs `rubin_scheduler.scheduler.sim_runner` from 15
minutes before -6 degree sunset on ``day_obs`` (or ``delay`` minutes after
-12 degree sunset) until -6 degree sunrise after ``sim_nights`` nights, or to
the end of the survey if ``sim_nights`` is None. Set ``keep_rewards=True`` to
record the survey rewards.

**Output.** `lsst_survey_sim.lsst_support.save_opsim` converts the
simulated observations to opsim format, appends them to the initial visits,
and optionally writes an opsim sqlite database (``observations`` table plus
an ``info`` table describing the run).

Choosing downtime and weather
=============================

`lsst_survey_sim.lsst_support.set_sim_flags` picks the most likely settings
from the start date and length of the simulation:

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Simulation
     - ``add_downtime``
     - ``real_downtime``
     - ``add_clouds``
     - downtime starts
   * - tonight or future, <= 2 nights
     - False
     - False
     - False
     - ``day_obs``
   * - tonight or future, > 2 nights
     - True
     - True
     - True
     - ``day_obs``
   * - starting in the past
     - True
     - True
     - False
     - today

* ``add_downtime`` adds simulated scheduled and unscheduled downtime. Even
  without it, the late start and early dome closure around twilight are
  applied. To leave out one type of downtime, set its flag to False:
  ``add_planned_downtime``, ``add_other_downtime``,
  ``add_engineering_downtime``, ``add_unscheduled_downtime`` (long) or
  ``add_fault_downtime`` (short); see :ref:`observatory_models`.
* ``real_downtime`` uses the time the FBS was actually on sky (from the
  previous visits) as the uptime before the downtime start date, so
  simulations of past nights only observe when the real survey did.
* ``add_clouds`` uses the standard cloud model instead of clear skies.

To run a full night with no downtime at all (from -12 degree twilight to -12
degree twilight), set all three to False.

Starting a simulation within a night
====================================

For the current night, `update_scheduler_start` sets where the simulation
starts:

* at the start of the night: sunset if it has not passed yet; now, if no
  science visits have been acquired; otherwise the time of the first science
  visit;
* after the last visit already acquired (``start_after_last_visit=True``):
  the night's visits are added to the scheduler and the simulation continues
  from the end of the last one;
* from a snapshot (``start_from_snapshot=True``, with the snapshot's
  ``summit_conditions``).

It returns the start MJD and the updated scheduler; then run
`rubin_scheduler.scheduler.sim_runner` from that MJD to sunrise (as
``notebooks/lsst_eval.ipynb`` does), rather than `run_sim`, which always
starts at the beginning of the night. Starting after the last visit only
makes sense for the current night, and not together with running the full
night without downtime.

Targets of opportunity
======================

`fetch_too_events` reads ToO alerts from the EFD for a time range and returns
a list of `~rubin_scheduler.scheduler.utils.TargetoO`. This needs access to
the base (or summit) EFD. Wrap them in a
`~rubin_scheduler.scheduler.utils.SimTargetooServer` and pass it to both
`setup_scheduler` and `setup_observatory`. The list is returned rather than
the server because the events sometimes need adjusting first (for example
their duration).

Slew overhead
=============

The model observatory reproduces the summit slew times (TMA settings plus a
3 s settle). Extra, randomized overhead can be added through ``run_sim``'s
``anomalous_overhead_func``, a callable taking the visit time and slew time
(seconds) and returning an extra offset (seconds):

* `lsst_survey_sim.lsst_support.SlewScatter` adds the absolute value of a
  normal distribution (scale ``OVERHEAD_SCATTER_SCALE`` = 1.75 s), matching
  the general scale of the summit scatter in early 2026.
* `rubin_sim.sim_archive.prenight.AnomalousOverheadFunc` is used by the
  ``run_lsst_sim`` command (``--anom_overhead_scale``,
  ``--anom_overhead_scatter``).

The more detailed :ref:`slew_scatter` (move-type dependent, fit to summit
data) is available as a separate model for evaluating or simulating visit
gaps; it is not yet connected to ``run_sim``.

Comparing with what happened
============================

For nights in the past, ``notebooks/lsst_eval.ipynb`` compares the simulation
with the real night: modeled vs. measured seeing (DIMM, RINGSS), visit-gap
histograms, DDF visit counts, and sky maps of the visits (see
:ref:`plotting`).
