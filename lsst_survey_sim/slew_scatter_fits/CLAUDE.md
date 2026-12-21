# Notes for updating the slew scatter model

User-facing description: `docs/slew_scatter.rst`. Keep it in step with any
refit or model change (its numbers come from the packaged fit).

## Layout

- `peak_mixture.py`: ExGauss log pdf / log sf, `estimate_floor`, `PeakMixture`
  (truncated ExGauss mixture; weights = softmax of a polynomial in
  standardized log covariate), `fit_best_k` (BIC).
- `slew_scatter_model.py`: `SlewResidualModel` (classify -> night floors ->
  per-move-type fits -> sample / logpdf / save / load). `SCHEMA_VERSION`
  guards the JSON; bump it when the saved format changes.
- `fit_slew_scatter.py`: `prepare_visits`, `fit_slew_scatter`,
  `load_slew_scatter_model` (packaged JSON by default), CLI
  `fit_slew_scatter` (registered in pyproject `[project.scripts]`).
- `data/slew_scatter_model.json`: packaged fit (package-data in pyproject).
- Test: `tests/test_slew_scatter_fits.py` (sampling still works, bounds hold).

## Facts confirmed by the user (don't re-derive or contradict)

- Input parquet columns: visit_id, day_obs, obs_start_mjd, visit_gap,
  slew_model, slew_distance, band, s_ra, s_dec, sky_rotation, altitude,
  azimuth, physical_rotator_angle. Nights are identified by `day_obs`.
- The slew model includes a 3 s TMA "settle" on the TMA branch only (inside
  the max over parallel components, not on the rotator). It is really the
  TMA vs rotator in-position reporting through different control loops. With
  it the lower edge of gap - slew is flat; keep it.
- Dome crawl is on: the dome starts and ends at max speed, accelerating
  outside the visit gap, so dome acceleration is irrelevant. The original
  dome max speed is kept (a faster speed over-corrected).
- Rotator-dominated slews come from one observing mode (a subset of
  `observation_reason`, not in the visit file). Their +2/+5/+10 s delays
  depend on the declination (s_dec) of the pointing, NOT on a rotator
  polling configuration: the configurations did not change on 20261205,
  the mix of fields observed in this mode did (COSMOS, dec ~+2, dominates
  after). Earlier I (wrongly) modelled this as poll_2s/poll_5s configs; the
  user corrected it on 2026-12-21. Verified: at fixed dec, nights before and
  after 20261205 behave the same.
- The night floor drops by ~1 s at 20261207 (the user spotted this; I had
  used 20261205), at all declinations; cause unknown. 20261205-1206 are
  in between (-0.12 s). From 20261207 the ordinary ~+5 s peak share also
  rises (median 7% -> 25% per night, p=0.001), and the ordinary jumps
  become a narrow +4.3 s peak instead of a broad 3-12 s hump. Not a clean
  step: the peak share was 14-18% on 20261129-1201 and varies 0-34% per
  night after. `config` labels (default before_/from_20261207) group night
  floors and select the ordinary fit (one per config with >= 1000 ordinary
  moves; pooled fit as fallback).
- Nights with very high floors (> 3 s above their config median) are nights
  where the scheduler scripts were not running at speed. Exclude them from
  the fit, automatically, for new data too (`max_floor_excess`).
- Cuts: d = gap - slew < -10 s (other issues) or > 30 s (faults from other
  systems) are outside the model. Ordinary scatter never below -1 s; dome
  moves (azimuth change > 30 deg) down to -6 s.
- Azimuth change is more reliable than slew time for dome moves.
- Leave nights before 20260601 out of the fits (`min_day_obs`, default
  20260601). There were no configuration changes 20260601-20260629, and
  nothing changes at the survey start (20260629) itself.
- Jumps are not expected to be serially correlated; apparent runs in time
  came from the pointing staying similar.

## Data history

- Packaged fit (current): visit file of 2026-12-21, 39,840 visits over 73
  nights 20260511-20261220. Nights < 20260601 dropped (17 nights). All 15
  June nights (20260603-20260630, incl. 0629/0630) and 20261128 are
  auto-excluded for high floors; 20261204 has too few visits. Used: 18,779
  visits from 39 nights (20260705-20261220).
- May 2026 differs: filter overruns ~3.6 s shorter, fewer +5 s dome delays.
  Ordinary moves in May look like later nights. May's rotator-only moves
  (34, all at dec ~+2) land near +4.6 s, consistent with the declination
  dependence (~0.7 s lower). The user chose to drop May (min_day_obs).
- June 2026: floors 4.5-6.8 s, 30-54% ordinary jumps (scheduler not at
  speed). Within-night lower edge is still mostly flat; night 20260611 is
  odd (median slew 12.9 s).
- A later file can contain more visits for its last night than the
  previous file (20261220 grew by 334 visits), so "unchanged" overlapping
  data still needs checking per night, not only per visit_id.

## Refit / update recipe

1. `fit_slew_scatter <parquet> lsst_survey_sim/slew_scatter_fits/data/slew_scatter_model.json`
   (~1.5 min for ~20k visits). Check the log: which nights were excluded
   automatically, counts per move type, nights per config.
2. Validate (all on the visits used in the fit, i.e. the `used` mask):
   - Lower edge: 5th percentile of r = gap - slew - floor for ordinary moves
     in slew bins 3-4, 4-5, 5-6, 6-8, 8-12, 12-20 s should all be ~0
     (within ~0.1 s). If it slopes, the slew model changed shape (compare
     old vs new slew_model per visit_id; check which branch changed).
   - Per move type (ordinary per config, rotator split by dec <= / > -15, dome,
     filter): simulated vs observed r quantiles 5/25/50/75/95%, compared
     with a parametric-bootstrap noise level for that sample size (small
     groups: ~1-3 s by chance).
   - Gap histogram (sample(offset="fitted")) vs actual, excluding
     auto-excluded nights.
3. Update the numbers in `docs/slew_scatter.rst` (floors per config, peak
   locations/weights, counts, nights excluded).
4. Run the checks below and the unit test.

When the user sends a new slew model version, first compare it to the
previous file per visit_id (old - new by slew-time bin and by rotator move)
before refitting: changes have repeatedly not been the uniform shift the
user expected.

## Pitfalls I hit before

- Don't compare a model median in one set of visits with a data quantile in
  another (e.g. per azimuth bin). Compare per visit (r = gap - model -
  floor) on the same visits. Doing otherwise gave a wrong dome-speed
  recommendation (~1.9 deg/s) that over-corrected.
- Sampled gaps vs actual gaps per visit always scatter in both directions:
  the model is distributional, not a per-visit predictor. Compare
  distributions (sim gap vs slew model, histograms), not sim vs actual.
- The median of a night mixing ordinary (~0) and rotator (~+5 s) moves is
  unstable between seeds; use quantiles.
- Auto-excluded nights are still simulated by `sample` with normal scatter,
  which makes them look wrong in pooled gap histograms; exclude them from
  comparisons.
- More ordinary peaks (4, 5) did not help; the remaining 11-18 s gap
  histogram excess was mostly the excluded nights.
- Dome fit picks a "peak" at about -22 s: it is a broad background
  truncated at -6 s, and it fits the fast tail best. Not a bug.
- The "floor" must not include dome moves (they pull it down).
- Don't impose a period boundary (e.g. the survey start) and then describe
  the data on either side of it: look at per-night floors, jump rates and
  lower edges first and let the data show where behaviour changes. I once
  attributed differences to "pre-survey" nights that were really May vs
  the (auto-excluded) June high-floor regime.
- Pooled lower-edge or quantile numbers across nights with very different
  floors can show slopes that are not there within any night.
- Check bin counts before quoting a bin: the ordinary 4-5 s slew bin has
  only ~10 visits.
- Find change dates from per-night values (floor, peak share), not from a
  date I assumed: the floor step is 20261207, not 20261205.
- Before attributing a change to a date or configuration, check whether
  the pointing/field mix changed (dec, alt, az, observing mode); the
  rotator "polling" story was really a declination effect.
- Dome fit (~250 visits) is loosely constrained: refits on nearly the same
  data give quite different peaks (e.g. -22/-0.5/+4.9 vs -1.1/+2.3/+24) that
  describe the same distribution. Judge it by simulated-vs-observed
  quantiles against a parametric-bootstrap noise level, not by its
  parameters.

## Tooling

- Repo style (pyproject): black/isort/ruff line length 110, docstrings and
  comments wrapped at 79 (pycodestyle max-doc-length via ruff "W"), mypy
  `disallow_untyped_defs`. Targets Python 3.14.
- mypy: use `.to_numpy()` not `.values` on pandas objects (pandas-stubs
  types `.values` as ndarray | ExtensionArray). Check mypy both with and
  without pandas-stubs/scipy-stubs.
- The user's device shell (Linux VM) has Python 3.10 with no scipy or
  linters; run black/isort/ruff/mypy/pytest in the cloud container (a
  Python 3.14 venv via `uv` for black's safety check), then copy files over.
- Don't commit; the user handles git.

## Open ideas (not done)

- If observation_reason becomes available in the visit file, check whether
  it explains the rotator mode (and other jumps) better than geometry.
- Per-night jump-rate variation (0-40%) is not modeled.
- Per-configuration fits for all move types (would allow modelling May-like
  periods instead of dropping them).
- Long dome moves: the slew model is ~1-2 s slow for 35-180 deg azimuth
  changes at the lower edge; currently absorbed by the dome scatter model.
