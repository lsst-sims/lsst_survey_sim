.. py:currentmodule:: lsst_survey_sim.lsst_support

.. _observatory_models:

###############################
Observatory and downtime models
###############################

`lsst_survey_sim.simulate_lsst.setup_observatory` combines a downtime model
from `survey_times` with a
`~rubin_scheduler.scheduler.model_observatory.ModelObservatory` from
`setup_observatory_summit` (default) or `setup_observatory_simulation`
(``baseline_observatory=True``). The helpers here can also be used directly.

Downtime: `survey_times`
========================

`survey_times` returns a ``survey_info`` dictionary with the survey start and
end, an almanac, per-night sunset/sunrise and hours of night, and the
``downtimes`` to give to the model observatory. Starting at
``downtime_start_day_obs``:

* Every night, the start of the night is blocked until
  ``minutes_after_sunset12`` after -12 degree sunset, and the dome closes
  ``early_dome_closure`` hours before -12 degree sunrise (as of December
  2025 the dome closes at -12 degrees).
* With ``add_downtime=True``, simulated downtime is added for
  ``new_downtime_ndays`` (default 11.2 years), seeded with ``random_seed``:

  - planned shutdowns (a list of dates in the code, e.g. the yearly
    mid-year maintenance shutdowns);
  - engineering time: the first part of every Tuesday and Thursday night
    (plus part of Fridays, as weather contingency) for six months, and one
    whole night every 25 nights;
  - random faults: up to three periods per night, with Gumbel-distributed
    lengths (location 0.3 h, scale 0.5 h), whose probability falls over the
    survey to a floor of 10%, tuned to the on-sky distribution of January
    2026;
  - whole-night unscheduled downtime from
    ``rubin_scheduler.site_models.UnscheduledDowntimeData``.

  Overlapping periods are merged.
* With ``real_downtime=True`` (together with ``add_downtime=True``) and the
  previous ``visits``, the time the FBS was actually on sky defines the
  uptime before ``downtime_start_day_obs``. This lets simulations of past
  nights, or from the start of the survey, match the real survey's
  availability.

``survey_info`` also reports the modeled ``system_availability`` and the
``downtime_per_night``, which ``notebooks/lsst_eval.ipynb`` uses to compare
modeled and real availability.

Model observatory
=================

Both setups use the standard seeing model, with optionally a fixed seeing
(``seeing=<float>``) or a seeing database (``seeing=<path>``); clear skies,
or the standard cloud model with ``add_clouds=True`` (optionally a
different cloud year via ``cloud_offset_year``, e.g. 22 for the 1997 El
Nino year, or a different ``cloud_db``); and an optional ToO server.

`setup_observatory_summit`
    Matches the summit. The TMA velocity, acceleration and jerk limits are
    read from the EFD at ``time_setup`` (the start of ``day_obs``); if the
    EFD is not reachable, `CURRENT_TMA_DEFAULT` is used (2 deg/s, 2 deg/s^2
    and 8 deg/s^3 in azimuth and altitude). The settle time is
    `EXPECTED_WAIT_SETTLE` (3 s), which covers the TMA and rotator
    in-position reporting (see :ref:`slew_scatter`). Filter changes take
    120 s plus ``close_loop_filter_time``, readout is 3.07 s, and
    closed-loop optics delays are removed.

`setup_observatory_simulation`
    Approximates average summit performance as in the baseline
    simulations: ``rubin_scheduler`` TMA movement settings at 20%
    (``tma_movement(20)``), 140 s filter changes and 3.07 s readout.

`survey_footprint` returns the current survey footprint per band and a WFD
mask at a given nside; `~lsst_survey_sim.simulate_lsst.setup_observatory`
adds these to ``survey_info``.

Constants
=========

`EXPECTED_WAIT_SETTLE`
    3.0 s settle / in-position wait added to TMA slews.
`CURRENT_TMA_DEFAULT`
    Fallback TMA limits when the EFD is not available.
`OVERHEAD_SCATTER_SCALE`
    1.75 s, the default scale of `SlewScatter`.
