.. py:currentmodule:: lsst_survey_sim.slew_scatter_fits

.. _slew_scatter:

##################
Slew scatter model
##################

`lsst_survey_sim.slew_scatter_fits` describes the scatter between the slew
model and the observed visit gaps, so that simulated visit gaps reproduce
what is seen at the summit. The packaged model was fit to visits from
2026-07-05 to 2026-12-20 (see :ref:`slew_scatter_data`), using a slew
model with a 3 s TMA settle, dome crawl on, and the original dome maximum
speed.

.. code-block:: python

    from lsst_survey_sim.slew_scatter_fits import load_slew_scatter_model, fit_slew_scatter

    model = load_slew_scatter_model()                    # packaged fit
    gaps = model.sample(visits, offset="mean", seed=1)   # simulated visit gaps
    model = fit_slew_scatter("visit_slew_info.parquet", "new_fit.json")  # refit

or from the command line::

    fit_slew_scatter visit_slew_info.parquet slew_scatter_model.json

The visit table needs ``visit_id``, ``day_obs``, ``obs_start_mjd``,
``slew_model``, ``slew_distance``, ``band``, ``azimuth``,
``physical_rotator_angle`` and ``s_dec``; fitting also needs
``visit_gap``. An optional ``config`` column labels each night's
configuration (see below).

What is fit
===========

For each visit,

    visit gap = slew model + night floor + scatter

**Night floor.** One value per night (``day_obs``): the "typical minimum" of
visit gap - slew model. It is computed from the data rather than fit by
likelihood: the 10th percentile of the lowest well-populated cluster of
gap - slew for that night (`estimate_floor`), using non-dome visits with slew
model <= 30 s. In the packaged fit, nights before 20261207 have a mean
floor of 0.56 s (spread 0.40 s); nights from 20261207 have a mean floor of
-0.49 s (spread 0.02 s). (20261205 and 20261206 are in between, at
-0.12 s.)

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
     - per configuration; before 20261207: -0.02, +0.88, +4.4 (broad);
       from 20261207: +0.07, +0.43, +4.3 (narrow)
     - log slew model time
   * - rotator
     - slew < 0.5 deg, rotator move > 1 deg
     - +2.0 (narrow), +1.7 (broad tail), +4.9, +9.5
     - declination (s_dec)
   * - dome
     - azimuth change > 30 deg
     - -1.1 (narrow, 2.7 s tail), +2.3 (broad, sigma 3.5 s)
     - log azimuth change
   * - filter
     - band changed
     - per-pair shift (+8.5 to +15.3, median +12.0) plus one broad shape
     - fixed

Move types are assigned in the order filter, dome, rotator, ordinary.

For rotator-only moves the weights are linear in declination: southern
pointings land almost entirely near +2 s (99% at -60 deg, 95% at -30 deg),
while near-equatorial pointings land mostly at +4.9 s (81% at 0 deg, 76%
at +5 deg) with a +9.5 s step (6-15%); the switch happens around
-15 deg (60% / 40%).

For dome moves the narrow peak dominates at 30-40 deg of azimuth change (89% at
35 deg) and the broad one above ~50 deg (>95%); a third, very small
component (<5%) covers the far tail. With only ~250 dome moves these
parameters are loosely constrained: refits on nearly the same data can give
different peaks while describing the same distribution.

Night configuration
-------------------

Each night has a configuration label. It groups the night floors (their
mean and spread for unseen nights, and the reference for the high-floor
exclusion) and selects the ordinary-move fit. Labels come from the
``config`` argument (a label, a mapping of night to label, or a function of
the night), a ``config`` column, or the default rule
``day_obs >= 20261207 -> "from_20261207"`` else ``"before_20261207"``.
From 20261207 the floor is ~1 s lower and ordinary moves have more, and
tighter, ~+5 s delays. Each configuration with at least 1,000 ordinary
moves gets its own ordinary fit; a night with an unknown label uses the
pooled ordinary fit and all nights as its floor reference.

Ordinary moves before 20261207 have a broad +3 to +12 s hump (19% of
moves at 6 s slews, rising to 30-57% for 10-100 s slews); from 20261207 the
delays form a narrow peak at +4.3 s (width 0.22 s) holding 21-25% of
moves, with very little beyond it.

Fitting method
==============

* Nights before ``min_day_obs`` (default 20260601) are left out.
* Visits with gap - slew outside -10 to +30 s are faults and are dropped.
* Nights with fewer than 10 usable visits get floor 0 and are left out.
  Nights whose floor is more than 3 s above their configuration's median
  floor (the scheduler not running at speed) are left out automatically;
  they keep their own floor for ``sample(offset="fitted")``.
* Peaks are fit by unbinned maximum likelihood on individual visits
  (L-BFGS-B, 6 random restarts). Every peak is truncated at -1 s (-6 s for
  dome moves), so the model never predicts scatter below that.
* The number of peaks is chosen by BIC for rotator, dome and filter moves
  and fixed at 3 for ordinary moves (in each configuration).
* Weights are a softmax linear in log slew time (ordinary), declination
  (rotator) or log azimuth change (dome). Peak locations are fixed.
* Filter-pair shifts are the pair's median residual shrunk toward the
  overall median with a pseudo-count of 10 changes.

Distribution of slews
=====================

The visit file has 39,840 visits over 73 nights (20260511-20261220). The
17 nights before 20260601 (10,673 visits) are left out. Of the remaining
29,167 visits, 28,765 pass the cuts, 136 fall below the truncation and
18,779 are used, from 39 nights.

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Move type
     - Visits
     - Typical slew
   * - ordinary
     - 16,712
     - mostly ~3 deg dithers with slew model 5-8 s (~13,300); ~2,600 at
       8-12 s; ~600 above 12 s
   * - rotator
     - 1,393
     - rotational dithers in ~3 deg steps with no telescope motion, in
       one observing mode; 1,041 near the equator (mostly at
       declinations of about +2 and -5 deg) and 352 further south
   * - dome
     - 245
     - azimuth changes of 30-180 deg, typically at high altitude
   * - filter
     - 429
     - slew model ~125 s

Sixteen nights were excluded for high floors (all 15 nights from 20260603
to 20260630, and 20261128) and one (20261204) for too few visits.

.. _slew_scatter_data:

Data selection
--------------

Looking night by night, the data fall into three periods:

* **May 2026 (before 20260601).** Floors of 0.4-2.8 s. Ordinary moves look
  like later nights, but filter-change overruns are ~3.6 s shorter (median
  7.9 s against 11.5 s) and dome moves have fewer +5 s delays. Pooling them
  blurred the dome and filter fits, so they are left out
  (``min_day_obs``). (May's rotator-only moves are all near +2 deg
  declination and land near +4.6 s, as the declination dependence below
  predicts, ~0.7 s lower.)
* **20260603-20260630.** Floors of 4.5-6.8 s and 30-54% of ordinary moves
  jumping: the scheduler not running at speed. All of these nights are
  excluded automatically by the high-floor rule. There is no change at the
  survey start (20260629): 0629 and 0630 behave like the rest of June.
* **From 20260705.** Floors near 0.5 s (-0.49 s from 20261207) and a flat
  lower edge; the ordinary jump rate falls from ~27% in early July to
  under 10% by mid-July.

How the data support the fit
============================

* **A flat floor.** For ordinary moves, the 5th percentile of
  gap - slew - floor is within 0.05 s of zero for every slew-time bin from
  3 to 20 s with more than a handful of visits (the 4-5 s bin has only 10),
  so the slew model with a 3 s TMA settle has the right minimum shape
  and one floor per night is enough. Removing the settle made this lower
  edge slope by ~1.5 s between 3 and 12 s slews, because the settle sits on
  the TMA branch of the slew model, in parallel with the rotator.
* **Rotator delays depend on declination.** Rotator-only moves (one
  observing mode) land at about +2, +5 or +10 s. Declination alone
  predicts which on held-out nights 80% of the time (63% by always guessing
  +5 s); rotator move size, altitude and hour angle do worse and add nothing
  to it. At a given declination, nights before and after early December
  behave the same: the apparent change was the mix of fields observed in
  this mode. Whether a near-equatorial move lands at +5 or +10 s is not
  predictable. Declination does not matter for ordinary or filter moves.
* **A change on 20261207.** The night floor drops by ~1 s, for pointings
  at all declinations, and the share of ordinary moves in the ~+5 s peak
  rises from a median of 7% per night to 25% (p = 0.001 across nights).
  The cause is not known. The peak share also varies a lot from night to
  night (0-34% from 20261207, and it was already 14-18% on 20261129-1201).
* **Dome-limited moves.** Above 30 deg of azimuth change the spread widens
  and its median rises with azimuth change (+0.9 s at 30-50 deg, +2.1 s at
  50-80 deg, +3.0 s above 80 deg). Dome crawl made the lower edge flat up
  to ~30 deg; a faster dome maximum speed over-corrected, so the original
  speed is kept.
* **Filter-pair dependence.** Filter-change overruns spread evenly from 0
  to 20 s and depend on the pair (shrunk shifts from +8.5 s for z->g to
  +15.3 s for r->z).
* **Jumps are not predictable per visit.** Sky position, rotator angle and
  move sizes predict which ordinary visits get the +4-10 s delay barely
  better than chance on held-out nights (AUC 0.5-0.6), so the model
  describes the delay as a probability whose weights depend only on slew
  time. Simulated and actual gaps for the same visit therefore scatter
  against each other; compare distributions, not individual visits.
* **Simulations match.** The largest difference between simulated and
  observed residual quantiles (5th-95th) is 0.02 s for ordinary moves
  before 20261207 and 0.33 s from 20261207 (pooling both periods gave 0.49
  and 1.60 s), 0.21 s for near-equatorial and 1.1 s for southern
  rotator-only moves (352 visits), 0.60 s for dome moves and 0.73 s for
  filter changes. These are within what sampling noise alone gives for the
  number of visits.

Known limitations
=================

* The 99th percentiles of the simulated scatter run ~1-3 s high (most for
  dome moves).
* Night-to-night variation of the ordinary jump rate (0-40% per night) is
  not modeled, beyond the change on 20261207.
* Excluded slow-scheduler nights are not modeled; their simulated gaps are
  too short and too narrow.
* 20261205 and 20261206 have floors between the two configurations
  (-0.12 s) and are grouped with the earlier nights.
