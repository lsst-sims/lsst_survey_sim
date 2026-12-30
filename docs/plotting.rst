.. py:currentmodule:: lsst_survey_sim.plot

.. _plotting:

########
Plotting
########

`lsst_survey_sim.plot` has quick sky maps for checking simulations, usually
of `rubin_sim.maf` metric bundles computed on the simulated visits.

`make_plot`
    Plot a HEALPix `~rubin_sim.maf.MetricBundle` with ``skyproj``, into a
    new figure or an existing ``ax``, optionally over a background:
    ``proj="laea"`` (default) is a Lambert azimuthal equal-area view
    centered on the south celestial pole; any other value gives a McBryde
    projection centered on R.A. ``lon_0``.

`get_background`
    A map of the current survey footprint (r-band weights, capped at 1,
    NaN outside the footprint) at a given nside, drawn in grey behind the
    visits to show where they fall relative to the survey.

`hp_laea`, `hp_moll`
    Very quick ``healpy`` views of a HEALPix array (Lambert azimuthal
    equal-area centered on the south pole, or Mollweide).

Example, mapping the number of visits per pixel in a simulated night centered
on the local sidereal time at midnight (``lst_mid_night``, in degrees):

.. code-block:: python

    import numpy as np
    import rubin_sim.maf as maf
    from lsst_survey_sim import plot

    metric = maf.CountMetric(col="observationStartMJD", metric_name="Nvisits")
    slicer = maf.HealpixSlicer(nside=64, lon_col="fieldRA", lat_col="fieldDec", verbose=False)
    bundle = maf.MetricBundle(metric, slicer, "")
    maf.MetricBundleGroup({"nvisits": bundle}, None).run_current("", visits.to_records())

    background = plot.get_background(nside=64)
    vmax = np.percentile(bundle.metric_values.compressed(), 95)
    fig = plot.make_plot(
        bundle, background=background, proj="mcbryde", lon_0=lst_mid_night, vmax=vmax, title="Simulated visits"
    )
