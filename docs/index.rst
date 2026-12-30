.. py:currentmodule:: lsst_survey_sim

.. _lsst_survey_sim_index:

###############
lsst_survey_sim
###############

Simulate current operations of Rubin LSST.

``lsst_survey_sim`` runs Feature Based Scheduler simulations that start from
the current state of the LSST survey: the visits already acquired, the
scheduler configuration in use at the summit, the mounted filters and the
current telescope performance. It is used for the nightly prenight
simulations and for evaluating survey progress.

.. toctree::
    :maxdepth: 2

    Installation <installation>
    Running simulations <running_simulations>
    Command-line tools <command_line>
    Observatory and downtime models <observatory_models>
    Plotting <plotting>
    Slew scatter model <slew_scatter>
    API <api>
