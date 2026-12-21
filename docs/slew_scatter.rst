.. py:currentmodule:: lsst_survey_sim.slew_scatter_fits

.. _slew_scatter:

##################
Slew scatter model
##################

`lsst_survey_sim.slew_scatter_fits` describes the scatter between the slew
model and the observed visit gaps, so that simulated visit gaps reproduce
what is seen at the summit. The packaged model was fit to visits from
2026-06-29 to 2026-12-20, using a slew model with a 3 s TMA settle, dome
crawl on, and the original dome maximum speed.

.. code-block:: python

    from lsst_survey_sim.slew_scatter_fits import load_slew_scatter_model, fit_slew_scatter

    model = load_slew_scatter_model()                    # packaged fit
    gaps = model.sample(visits, offset="mean", seed=1)   # simulated visit gaps
    model = fit_slew_scatter("visit_slew_info.parquet", "new_fit.json")  # refit

or from the command line::

    fit_slew_scatter visit_slew_info.parquet slew_scatter_model.json

The visit table needs ``visit_id``, ``day_obs``, ``obs_start_mjd``,
``slew_model``, ``slew_distance``, ``band``, ``azimuth`` and
``physical_rotator_angle``; fitting also needs ``visit_gap``. An optional
``rotator_config`` column labels the control-system configuration.

What is fit
===========

For each visit,

    visit gap = slew model + night floor + scatter

**Night floor.** One value per night (``day_obs``): the "typical minimum" of
visit gap - slew model. It is computed from the data rather than fit by
likelihood: the 10th percentile of the lowest well-populated cluster of
gap - slew for that night (`estimate_floor`), using non-dome visits with slew
model <= 30 s. In the packaged fit, nights with 2 s rotator polling have a
mean floor of 0.61 s (spread 0.37 s); nights with 5 s polling have a mean
floor of -0.42 s (spread 0.14 s).

**Scatter.** A mixture of peaks, fit separately for each move type. Each peak
is an exponentially-modified Gaussian (a Gaussian plus a one-sided
exponential tail), truncated below and renormalized.

.. list-table::
   :header-rows: 1
   :widths: 18 30 34 18

   * - Move type
     - Definition
     - Peaks (s above the floor)
     - Weights depend on
   * - ordinary
     - everything else
     - -0.06, +0.64, +4.26
     - log slew model time
   * - rotator, 2 s polling
     - slew < 0.5 deg, rotator move > 1 deg
     - +1.9 (63%), +5.0 (20%), broad (17%)
     - fixed
   * - rotator, 5 s polling
     - same, nights from 20261205
     - +4.9 (73%), +9.5 (13%), ~+2 (14%)
     - fixed
   * - dome
     - azimuth change > 30 deg
     - -0.5, +4.9, broad background
     - log azimuth change
   * - filter
     - band changed
     - per-pair shift (+8.5 to +15.3, median +12.1) plus one broad shape
     - fixed

Move types are assigned in the order filter, dome, rotator, ordinary. The
dome model's broad background (centered far below zero, truncated at -6 s)
captures the occasional large-azimuth move that is several seconds faster
than the slew model; its weight grows from <1% at 35 deg to ~35% at 150 deg.

Rotator configuration
---------------------

Rotator-only moves are fit separately for each control-system
configuration. Labels come from the ``rotator_config`` argument (a label, a
mapping of night to label, or a function of the night), a
``rotator_config`` column, or the default rule
``day_obs >= 20261205 -> "poll_5s"`` else ``"poll_2s"``. When the polling
interval changes again, label those nights with the matching
configuration; a new configuration needs a refit.

Fitting method
==============

* Visits with gap - slew outside -10 to +30 s are faults and are dropped.
* Nights with fewer than 10 usable visits get floor 0 and are left out.
  Nights whose floor is more than 3 s above their configuration's median
  floor (the scheduler not running at speed) are left out automatically;
  they keep their own floor for ``sample(offset="fitted")``.
* Peaks are fit by unbinned maximum likelihood on individual visits
  (L-BFGS-B, 6 random restarts). Every peak is truncated at -1 s (-6 s for
  dome moves), so the model never predicts scatter below that.
* The number of peaks is chosen by BIC for rotator, dome and filter moves
  and fixed at 3 for ordinary moves.
* Weights are a softmax linear in log slew time (ordinary) or log azimuth
  change (dome). Peak locations do not depend on slew time.
* Filter-pair shifts are the pair's median residual shrunk toward the
  overall median with a pseudo-count of 10 changes.

Distribution of slews
=====================

The packaged fit used 20,865 visits over 43 nights: 20,574 pass the cuts,
48 fall below the truncation and 18,448 are used.

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Move type
     - Visits
     - Typical slew
   * - ordinary
     - 16,466
     - mostly ~3 deg dithers with slew model 5-8 s (~13,000); 2,500 at
       8-12 s; ~800 above 12 s
   * - rotator
     - 1,318
     - rotational dithers in ~3 deg steps with no telescope motion
       (370 with 2 s polling, 948 with 5 s polling)
   * - dome
     - 243
     - azimuth changes of 30-180 deg, typically at high altitude
   * - filter
     - 421
     - slew model ~120 s

Three nights (20260629, 20260630, 20261128) were excluded for high floors
and one (20261204) for too few visits.

How the data support the fit
============================

* **A flat floor.** For ordinary moves, the 5th percentile of
  gap - slew - floor is within 0.08 s of zero for every slew time from 3 to
  20 s, so the slew model with a 3 s TMA settle has the right minimum shape
  and one floor per night is enough. Removing the settle made this lower
  edge slope by ~1.5 s between 3 and 12 s slews, because the settle sits on
  the TMA branch of the slew model, in parallel with the rotator.
* **Stepped rotator delays.** Rotator-only moves land at about +2, +5 and
  +10 s, the signature of a control-system polling loop. The 5 s steps
  appear from the 20261205 configuration change.
* **Dome-limited moves.** Above 30 deg of azimuth change the spread widens
  and its median rises with azimuth change (+0.9 s at 30-50 deg, ~+3 s
  above 80 deg). Dome crawl made the lower edge flat up to ~30 deg; a
  faster dome maximum speed over-corrected, so the original speed is kept.
* **Filter-pair dependence.** Filter-change overruns spread evenly from 0
  to 20 s and depend on the pair (shrunk shifts from +8.5 s for z->g to
  +15.3 s for r->z).
* **Jumps are not predictable per visit.** Sky position, rotator angle and
  move sizes predict which ordinary visits get the +4-10 s delay barely
  better than chance on held-out nights (AUC 0.5-0.6), so the model
  describes the delay as a probability whose weights depend only on slew
  time. Simulated and actual gaps for the same visit therefore scatter
  against each other; compare distributions, not individual visits.
* **Simulations match.** Simulated and observed residual quantiles
  (5th-95th) agree within ~0.3 s for every move type, and the simulated
  visit-gap histogram matches for the nights used in the fit.

Known limitations
=================

* The 99th percentiles of the simulated scatter run 1-4 s high.
* Night-to-night variation of the ordinary jump rate (3-40% per night) is
  not modeled.
* Excluded slow-scheduler nights are not modeled; their simulated gaps are
  too short and too narrow.
* On 5 s polling nights ordinary jumps form a tighter peak (+4-6 s) than
  the pooled ordinary fit; a per-configuration ordinary fit would help.
