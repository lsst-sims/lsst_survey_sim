import argparse
import logging
import os
import pickle
import sqlite3
import subprocess
import time
import warnings
from typing import Any, Callable

import astropy.units as u
import git
import healpy as hp
import numpy as np
import pandas as pd
import rubin_nights.dayobs_utils as rn_dayobs
import rubin_nights.lfa_data as rn_lfa
import rubin_nights.rubin_sim_addons as rn_sim
import yaml
from astroplan import Observer
from astropy.time import Time, TimeDelta
from httpx2 import HTTPStatusError, RequestError
from rubin_nights import augment_visits, connections
from rubin_nights.consdb_query import ConsDbFastAPI, ConsDbTap
from rubin_nights.influx_query import InfluxQueryClient
from rubin_nights.reference_values import API_ENDPOINTS
from rubin_scheduler.scheduler import sim_runner
from rubin_scheduler.scheduler.features import Conditions
from rubin_scheduler.scheduler.model_observatory import ModelObservatory
from rubin_scheduler.scheduler.schedulers import CoreScheduler, DateSwapBandScheduler, SimpleBandSched
from rubin_scheduler.scheduler.utils import ObservationArray, SchemaConverter, SimTargetooServer, TargetoO
from rubin_scheduler.utils import DEFAULT_NSIDE, SURVEY_START_MJD, Site

try:
    from rubin_sim.sim_archive import make_sim_data_dir
except ImportError:
    pass
from rubin_sim.sim_archive.make_snapshot import get_scheduler_from_config
from rubin_sim.sim_archive.prenight import AnomalousOverheadFunc

from . import lsst_support

LOGGER = logging.getLogger(__name__)

"""Module implementing the configuration and running of simulations."""

__all__ = [
    "SCIENCE_PROGRAMS",
    "get_endpoints",
    "get_summit_versions",
    "get_config_repo",
    "parse_config_yaml",
    "fetch_previous_visits",
    "fetch_too_events",
    "setup_scheduler",
    "setup_band_scheduler",
    "setup_observatory",
    "update_scheduler_start",
    "run_sim",
    "summit_database_cli",
    "fetch_lsst_visits_cli",
    "make_lsst_scheduler_cli",
    "make_model_observatory_cli",
    "make_band_scheduler_cli",
    "run_lsst_sim_cli",
]

CONFIG_SCRIPT_BACKUP = {
    "maintel": "Scheduler/feature_scheduler/maintel/fbs_config_lsst_survey.py",
    "auxtel": "Scheduler/feature_scheduler/auxtel/fbs_spec_flex_survey.py",
}

SCIENCE_PROGRAMS = ("BLOCK-407", "BLOCK-408", "BLOCK-416", "BLOCK-417", "BLOCK-419", "BLOCK-421", "BLOCK-430")
"""Science_program values to include for the default LSST survey visits.
"""


# Endpoints already set up by `_get_endpoints`, for each site.
_ENDPOINTS_CACHE: dict[str, dict] = {}


def _get_endpoints(tokenfile: str | None, site: str) -> dict:
    # Cache on the site only - the tokenfile is not checked.
    if site in _ENDPOINTS_CACHE:
        return _ENDPOINTS_CACHE[site]

    consdb_only = False
    try:
        endpoints = connections.get_clients(tokenfile=tokenfile, site=site)
    except HTTPStatusError:
        # This means contact with repertoire didn't work.
        consdb_only = True
        LOGGER.exception("Could not contact repertoire for EFD creds.")
    except RequestError:
        consdb_only = True
        LOGGER.exception("Could not contact repertoire for EFD creds.")
    except ValueError:
        # This means something happened but might be just usdf-dev.
        consdb_only = True
        LOGGER.exception("Other error with getting influx db creds.")
    if consdb_only:
        # Ok, we couldn't get EFD credentials.
        # Just set up consdb only.
        endpoints = {}
        endpoints["consdb"] = ConsDbFastAPI(
            API_ENDPOINTS[site], auth_token=connections.get_access_token(tokenfile)
        )
        endpoints["consdb_tap"] = ConsDbTap(
            API_ENDPOINTS[site], auth_token=connections.get_access_token(tokenfile)
        )
    _ENDPOINTS_CACHE[site] = endpoints
    return endpoints


def get_endpoints(tokenfile: str | None = None, site: str = "usdf", force_refresh=False) -> dict:
    """Generate and cache connections to some data services -
    see `rubin_nights.connections.get_clients`.

    Parameters
    ----------
    tokenfile
        Path to the RSP tokenfile.
        See also `rubin_nights.connections.get_access_token`.
        Default None will use `ACCESS_TOKEN` environment variable
        or fall back to $HOME/.lsst/usdf_rsp.
    site
        The site (`usdf`, `usdf-dev`, `summit` ..) location at
        which to query services. Must match tokenfile origin.
    force_refresh
        If True, force a refresh of the cached endpoints.
        The endpoints are cached for each site, whatever the tokenfile,
        so this is needed to change to a different tokenfile.

    Returns
    -------
    endpoints : `dict`
        The cached endpoints to data services.
    """
    if force_refresh:
        _ENDPOINTS_CACHE.clear()
    return _get_endpoints(tokenfile, site)


def get_summit_versions(
    day_obs: int, tokenfile: str | None = None, site: str = "usdf", telescope: str = "simonyi"
) -> dict:
    """Get the versions of the LSST software on Summit, deployed at the
    start of dayobs.

    Parameters
    ----------
    day_obs
        The day_obs (YYYYMMDD). Get the versions at the start of the day_obs.
    tokenfile
        Path to the RSP tokenfile.
        See also `rubin_nights.connections.get_access_token`.
        Default None will use `ACCESS_TOKEN` environment variable.
    site
        The site (`usdf`, `usdf-dev`, `summit` ..) location at
        which to query services. Must match tokenfile origin.
    telescope
        Which telescope to check for versions.
        simonyi maps to ScriptQueue 1, auxtel to ScriptQueue 2.

    Notes
    -----
    The endpoints are cached between different usages in the same
    process. Call `get_endpoints` with `force_refresh=True` to force
    a new setup of the endpoint connections.
    """
    # configuration information
    endpoints = get_endpoints(tokenfile=tokenfile, site=site)
    sunset, sunrise = rn_dayobs.day_obs_sunset_sunrise(day_obs, sun_alt=-12)

    # Bail and just use develop if could not contact EFD.
    if "efd" not in endpoints:
        LOGGER.warning("Could not contact EFD, fallback to `develop`.")
        if telescope.lower() == "auxtel":
            config_yaml = "auxtel_fbs_spec_flex_survey.yaml"
        else:
            config_yaml = "fbs_config_lsst_survey.yaml"
        return {
            "fbs_version": "unknown",
            "config_repo": "ts_config_scheduler",
            "config_version": "develop",
            "config_yaml_root": "Scheduler/v10",
            "config_yaml": config_yaml,
            "config_df": pd.DataFrame([]),
        }

    # Now assume efd available.
    if "aux" in telescope.lower():
        queue_index = 2
    else:
        queue_index = 1

    q = endpoints["efd"].select_top_n(
        "lsst.sal.Scheduler.logevent_configurationApplied",
        ["configurations", "salIndex", "private_origin", "url", "version"],
        1,
        time_cut=sunset,
        index=queue_index,
    )
    q2 = endpoints["efd"].select_time_series(
        "lsst.sal.Scheduler.logevent_configurationApplied",
        ["configurations", "salIndex", "private_origin", "url", "version"],
        sunset,
        sunrise,
        index=queue_index,
    )
    q = pd.concat([q, q2])

    def strip_repo(x: pd.Series):
        # Pull out the repo name (ts_config_scheduler expected currently).
        return x.url.split("/")[-3]

    def strip_yaml_root(x: pd.Series):
        # Pull out the directory for the yaml configuration.
        # This will be something like Scheduler/v10.
        # Ensure it looks like a relative path (lstrip /).
        return "/".join(x.url.split("/")[-2:]).lstrip("/")

    def strip_version(x: pd.Series):
        # Pull out the deployed version tag.
        return x.version.replace("heads/", "")

    def strip_yaml(x: pd.Series):
        # Pull out the name of the yaml configuration file.
        return x.configurations.split(",")[-1]

    config_repo = q.apply(strip_repo, axis=1)
    config_version = q.apply(strip_version, axis=1)
    config_yaml_root = q.apply(strip_yaml_root, axis=1)
    config_yaml = q.apply(strip_yaml, axis=1)

    configs = pd.DataFrame(
        [config_repo, config_version, config_yaml_root, config_yaml],
        columns=q.index,
        index=["config_repo", "config_commit", "config_yaml_root", "config_yaml"],
    ).T

    q = endpoints["efd"].select_top_n(
        "lsst.sal.Scheduler.logevent_dependenciesVersions",
        ["scheduler", "downtimeModel"],
        1,
        time_cut=sunset,
        index=queue_index,
    )
    q2 = endpoints["efd"].select_time_series(
        "lsst.sal.Scheduler.logevent_dependenciesVersions",
        ["scheduler", "downtimeModel"],
        sunset,
        sunrise,
        index=queue_index,
    )
    q = pd.concat([q, q2])

    fbs_version = q["downtimeModel"].iloc[-1]

    return {
        "fbs_version": fbs_version,
        "config_repo": config_repo.iloc[-1],
        "config_version": config_version.iloc[-1],
        "config_yaml_root": config_yaml_root.iloc[-1],
        "config_yaml": config_yaml.iloc[-1],
        "config_df": configs,
    }


def get_config_repo(
    ts_config_scheduler_commit: str,
    clone_path: str = "ts_config_scheduler",
) -> None:
    """Git clone/checkout ts_config_scheduler and set it to the desired commit.

    Parameters
    ----------
    ts_config_scheduler_commit
        Git branch .. could be a hash.
    clone_path
        The location to clone the repo.
        Join with the remainder of the path to the configuration scripts.


    Notes
    -----
    The commit in use at the summit for `ts_config_scheduler_commit` can
    be returned in `config_version` from `get_summit_versions`.
    For most uses, it's also reasonable to just use `develop`.
    """
    repo_url = "https://github.com/lsst-ts/ts_config_scheduler"

    # Clone new or use existing repo.
    if not os.path.isdir(clone_path):
        repo = git.Repo.clone_from(repo_url, clone_path)
        LOGGER.info(f"ts_config_scheduler repository cloned to: {clone_path}.")
    else:
        repo = git.Repo(clone_path)
        LOGGER.info(f"Directory {clone_path} already exists. Let's assume it's the repo.")
        repo.git.checkout("develop")
        repo.git.pull()
    # Check out the commit
    repo.git.checkout(ts_config_scheduler_commit)
    LOGGER.info(f"Checked out commit {ts_config_scheduler_commit} in {clone_path}.")


def parse_config_yaml(
    clone_path,
    config_yaml_root: str = "Scheduler/v10",
    config_yaml: str = "fbs_config_lsst_survey.yaml",
    telescope: str = "simonyi",
) -> dict:
    """Find the config_script_path and the corresponding
    config_ddf_script_path for the current version of ts_config_scheduler.

    Parameters
    ----------
    clone_path
        The directory containing the ts_config_scheduler (or equivalent) repo.
        Join with the remainder of the path to the configuration scripts.
    config_yaml_root
        The path from clone_path to the root of the yaml configuration files.
    config_yaml
        The name of the yaml configuration file.

    Returns
    -------
    config_script_path, config_ddf_script_path : `str`, `str`
        The FBS configuration file and the DDF configuration script.
        If `fbs` is  not in the discovered configuration script,
        CONFIG_SCRIPT_BACKUP will be used instead.
    """

    # Find configuration files:
    with open(os.path.join(clone_path, config_yaml_root, config_yaml), "r") as file:
        data = yaml.safe_load(file)
    # Parse out the actual configuration file in use
    if "aux" in telescope.lower():
        queue = "auxtel"
    else:
        queue = "maintel"
    summit_config_path = data[queue]["feature_scheduler_driver_configuration"]["scheduler_config"]
    config_path = summit_config_path.split("ts_config_scheduler")[-1]
    # Ensure this looks like a relative path after the split.
    config_path = config_path.lstrip("/")
    # But only accept it if 'fbs' is part of the name.
    if "fbs" in config_path:
        config_script_path = os.path.join(clone_path, config_path)
    else:
        # There are other configs that can be in use
        # but we are not likely to be interested in simulating those.
        # Fall back:
        LOGGER.warning("Fell back  to default configuration value")
        config_script_path = os.path.join(clone_path, CONFIG_SCRIPT_BACKUP[queue])

    # Now try to set the DDF config path, if desired.
    # This is used to generate the pre-computed DDF observations,
    # if not already present.
    # The value can be safely set to None, if the precomputed observations
    # (a file like `ts_ddf_array_<hash>.npz`)
    # appropriate for this configuration exists in `RUBIN_SIM_DATA_DIR`.
    config_ddf_script_path = None
    if queue != "auxtel":
        with open(config_script_path, "r") as file:
            for line in file:
                if "science_program = " in line:
                    # This has to hope that the FBS config and DDF scripts
                    # follow these conventions for naming and capitalization.
                    program = line.strip().replace("science_program = ", "")
                    program = program.replace("BLOCK-", "block_")
                    program = program.replace('"', "")
                    config_ddf_script_path = os.path.join(
                        clone_path, "Scheduler/ddf_gen", f"lsst_ddf_gen_{program}.py"
                    )
    return {"config_script_path": config_script_path, "config_ddf_script_path": config_ddf_script_path}


def _build_previous_visits_query(
    day_obs: int,
    min_day_obs: int = 20260629,
    science_programs: tuple[str] | None = None,
) -> str:
    """Just a convenience function to move this big string out of the way."""
    if science_programs is None:
        science_programs = SCIENCE_PROGRAMS
    # Just be sure we weren't handed a list, which will make sql unhappy.
    if isinstance(science_programs, list):
        science_programs = tuple(science_programs)
    LOGGER.info(f"Querying for visits in programs {science_programs}")

    visit1_cols = [
        "visit_id",
        "day_obs",
        "seq_num",
        "obs_start",
        "obs_start_mjd",
        "obs_end",
        "obs_end_mjd",
        "exp_midpt",
        "exp_midpt_mjd",
        "s_ra",
        "s_dec",
        "sky_rotation",
        "band",
        "altitude",
        "azimuth",
        "exp_time",
        "shut_time",
        "dark_time",
        "exposure_name",
        "group_id",
        "img_type",
        "target_name",
        "observation_reason",
        "science_program",
        "scheduler_note",
        "can_see_sky",
        "vignette",
        "vignette_min",
        "airmass",
        "zenith_distance",
        "focus_z",
        "dimm_seeing",
        "wind_dir",
        "wind_speed",
        "humidity",
        "air_temp",
    ]
    vcols = " ".join([f"v.{col}," for col in visit1_cols]).rstrip(",")
    visit1_quicklook_cols = [
        "visit_id",
        "physical_rotator_angle",
        "astrom_dec",
        "astrom_ra",
        "astrom_sky_rotation",
        "astrom_offset_mean_median",
        "aos_fwhm",
        "donut_blur_fwhm",
        "psf_area_median",
        "psf_sigma_median",
        "psf_sigma_95",
        "psf_sigma_05",
        "psf_ixx_median",
        "psf_ixy_median",
        "psf_iyy_median",
        "guider_l0",
        "guider_total_seeing",
        "guider_psf_fwhm",
        "guider_free_seeing",
        "guider_ground_layer_seeing",
        "guider_mid_layer_seeing",
        "ringss_seeing",
        "seeing_zenith_500nm_median",
        "high_snr_source_count_median",
        "low_snr_source_count_median",
        "n_psf_star_median",
        "eff_time_median",
        "eff_time_zero_point_scale_median",
        "last_correction_visit_id",
        "pixel_scale_median",
        "sky_bg_median",
        "sky_noise_median",
        "zero_point_median",
        "stats_mag_lim_median",
    ]
    qcols = " ".join([f"q.{col}," for col in visit1_quicklook_cols]).rstrip(",")

    query = (
        f"select {vcols}, {qcols} from cdb_lsstcam.visit1 as v, "
        f"cdb_lsstcam.visit1_quicklook as q "
        f"where v.visit_id = q.visit_id and "
        f"v.day_obs >= {min_day_obs} and v.day_obs < {day_obs} and "
        f"v.science_program in {science_programs}"
    )
    return query


def fetch_previous_visits(
    day_obs: int,
    min_day_obs: int = 20260629,
    tokenfile: str | None = None,
    site: str = "usdf",
    convert_to_opsim: bool = True,
    fetch_with_tap: bool = True,
    science_programs: tuple[str] | None = None,
) -> pd.DataFrame | None:
    """Fetch relevant visits from the Consdb.

    Parameters
    ----------
    day_obs
        Return visits with day_obs < `day_obs` (integer day_obs).
    min_day_obs
        The first day obs to query.
        This should be set to the survey start for v5.3 configuration.
    tokenfile
        Path to the RSP tokenfile.
        See also `rubin_nights.connections.get_access_token`.
        Default None will use `ACCESS_TOKEN` environment variable.
    site
        The site (`usdf`, `usdf-dev`, `summit` ..) location at
        which to query services. Must match tokenfile origin.
    convert_to_opsim
        If True, convert to opsim format with rubin_nights.consdb_to_opsim.
        If False, keep in consdb format.
    fetch_with_tap
        If True, use the TAP client. If False, use the FastAPI client.
        Both clients require USDF RSP authorization.
    science_programs
        If not specified, uses the SCIENCE_PROGRAMS.
        An option is provided, if evaluating non-standard FBS configurations.

    Returns
    -------
    visits : `pd.DataFrame` or None
        DataFrame containing (optionally) opsim-formatted visit information
        from the consdb for the LSST visits up to day_obs.
        Is None if no visits available.
    """
    # Get the survey visits from the ConsDB.
    endpoints = get_endpoints(tokenfile=tokenfile, site=site)
    if fetch_with_tap:
        consdb = endpoints["consdb_tap"]
    else:
        consdb = endpoints["consdb"]

    t0 = time.time()
    instrument = "lsstcam"
    query = _build_previous_visits_query(day_obs, min_day_obs, science_programs)
    visits = consdb.query(query)
    LOGGER.info(f"Fetched {len(visits)} visits.")
    t1 = time.time()
    LOGGER.debug(f"Query to fetch previous visits: {t1-t0} seconds.")
    if len(visits) > 0:
        t0 = time.time()
        # Augment visits adds some additional columns.
        visits = augment_visits.augment_visits(visits, instrument)
        # Remove known bad visits.
        bad_visit_ids = augment_visits.fetch_excluded_visits("lsstcam")
        visits = augment_visits.exclude_visits(visits, bad_visit_ids)
        # Replace Nans in measured seeing if any remain.
        fill_value = 3.0
        fwhm = np.where(np.isnan(visits.fwhm_eff.values), fill_value, visits.fwhm_eff.values)
        visits.loc[:, "fwhm_eff"] = fwhm
        if convert_to_opsim:
            # Convert consdb visits to opsim visits
            visits = rn_sim.consdb_to_opsim(visits)
        t1 = time.time()
        LOGGER.debug(f"Augmenting and converting previous visits: {t1-t0} seconds.")
    else:
        visits = None
    return visits


def fetch_too_events(t_start: Time, t_end: Time, too_client: InfluxDBClient) -> list[TargetoO] | None:
    """Fetch ToO triggers from EFD and convert to TargetoO events.

    Parameters
    ----------
    t_start, t_end
        Time period to check the EFD for too_alerts.
    too_client
        The InfluxDBClient to use to connect to the lsst.scimma database.

    Returns
    -------
    toos : `list` [ `rubin_scheduler.scheduler.utils.TargetoO` ] or None
        List of `rubin_scheduler.scheduler.utils.TargetoO` objects.
        Returns None if no ToOs were within t_start to t_end or
        if there was an error connecting or processing the ToOs.

    Notes
    -----
    The returned list of `TargetoO` objects should be passed to a
    `rubin_scheduler.scheduler.utils.SimTargetooServer`:

    >>> too_server = SimTargetooServer(toos)

    As currently there are likely to be changes to make to the
    returned too values (such as updating the 'event_duration'),
    only the list (not the SimTargetooServer) is returned here.
    """
    alerts = too_client.select_time_series("lsst.scimma.too_alert", "*", t_start, t_end)
    if len(alerts) > 0:
        # Find columns with reward_maskXXX and sort them in order
        reward_map_idxs = sorted(
            [int(c.split("reward_map")[-1]) for c in alerts.columns if "reward_map" in c and "nside" not in c]
        )
        reward_map_cols = [f"reward_map{c}" for c in reward_map_idxs]
        ra, dec = np.radians(hp.pix2ang(32, reward_map_idxs, nest=False, lonlat=True))

        # (note that the reward_map cols are in NEST order and FBS expects RING
        def _alert_to_too(a: pd.Series) -> TargetoO:
            reward_map = np.zeros(hp.nside2npix(a.reward_map_nside), bool)
            reward_map[reward_map_idxs] = a[reward_map_cols].values
            reward_map = hp.reorder(reward_map, n2r=True)
            ra_rad_center = ra[reward_map].mean()
            dec_rad_center = dec[reward_map].mean()
            try:
                mjd_time = Time(a.event_trigger_timestamp, format="isot", scale="utc").tai.mjd
            except ValueError:
                LOGGER.error(f"Could not convert timestamp {a.event_trigger_timestamp}")
                return None
            too = TargetoO(
                tooid=a.source,
                footprint=reward_map,
                ra_rad_center=ra_rad_center,
                dec_rad_center=dec_rad_center,
                mjd_start=mjd_time,
                # We will need to update duration in ts_scheduler too
                duration=10.0,
                too_type=a.alert_type,
                posterior_distance=None,
            )
            return too

        alerts["counter"] = np.arange(1, len(alerts) + 1, 1)
        toos = alerts.apply(_alert_to_too, axis=1)
        toos = [too for too in toos if too is not None]
    else:
        LOGGER.info(f"No alerts found at {too_client}")
        toos = None
    return toos


def setup_scheduler(
    config_script_path: str,
    config_ddf_script_path: str | None = None,
    day_obs: int | None = None,
    too_server: SimTargetooServer | None = None,
    band_scheduler: DateSwapBandScheduler | None = None,
    initial_opsim: pd.DataFrame | None = None,
    opsim_filename: str | None = None,
) -> tuple[CoreScheduler, pd.DataFrame, int]:
    """Set up the survey scheduler.
     Read previous visits into scheduler for startup.

    Parameters
    ----------
    config_script_path
        The path to the scheduler configuration file.
    config_ddf_script_path
        The path to the associated DDF configuration file.
        If provided, this script will be run in order to generate the
        pre-generated DDF observations. If the pre-gen array already
        exists, the current lsst_ddf_gen scripts exit quickly.
    day_obs
        The day_obs (integer) of the day on which to start the simulation.
        Is used to constrain input visits to < day_obs, as well as
        to load ToOs from the ToO server, as relevant.
        The default of None will be replaced with 'today'.
    too_server
        A `SimTargetooServer` wrapping a list of TargetoO
        (target of opportunity) events.
        This is needed so that the scheduler ToO surveys know about
        previous ToOs and can appropriate set obs_wanted.
        The too_server must still be passed to the model observatory
        to provide event triggers in the future.
        If None, scheduler will be activated without any prior ToO knowledge.
    band_scheduler
        The BandScheduler to determine current mounted filters.
        This is needed for setting up obs_wanted for the ToO surveys.
    initial_opsim
        If initial_opsim is not None, use this dataframe instead of
        reading from disk. These should be *opsim* formatted visits.
        If not None, this will ignore all other kwargs.
    opsim_filename
        Get previous visits from a file, instead of using initial_opsim.

    Returns
    -------
    scheduler, initial_opsim, nside : `CoreScheduler`, `pd.DataFrame`, `int`
        The configured scheduler, the opsim-formatted visits dataframe
        used to initialize the scheduler, and the nside for the scheduler.
    """
    # Run the ddf config - spawns subprocess
    # as the DDF scripts are intended to be run from the command line and
    # weren't written with a separate 'main' function (and the hash of
    # the file matters).
    if config_ddf_script_path is not None:
        # Run the DDF configuration
        result = subprocess.run(config_ddf_script_path, capture_output=True)
        LOGGER.info(result.stdout)
        if len(result.stderr) > 0:
            LOGGER.error(result.stderr)

    # Set up the scheduler from the config file from ts_config_ocs.
    nside, scheduler = get_scheduler_from_config(config_script_path)

    if day_obs is None:
        day_obs = rn_dayobs.today_day_obs()
    day_obs_time = rn_dayobs.day_obs_to_time(day_obs)

    # Set up ToOScriptedSurveys to be ready for ToOs.
    if too_server is not None and band_scheduler is not None:
        too_objs = too_server(day_obs_time.mjd)
        if too_objs is not None:
            LOGGER.info(f"Adding {len(too_objs)} ToO to FBS setup.")
            for too in too_objs:
                # Do this one at a time right now because of too.mjd
                conditions = Conditions(nside=nside, mjd=too.mjd_start)
                conditions.mounted_bands = band_scheduler(conditions)
                conditions.current_band = "r"
                conditions.targets_of_opportunity = [too]
                # Update conditions in surveys so they set up obs_wanted.
                for surveys in scheduler.survey_lists:
                    for survey in surveys:
                        survey.update_conditions(conditions)
        else:
            LOGGER.info("Received too_server but no active ToOs.")

    # Add previous observations.
    if initial_opsim is None:
        if opsim_filename is not None:
            # Read from the datafile `filename`.
            con = sqlite3.connect(opsim_filename)
            initial_opsim = pd.read_sql("select * from observations;", con)
        else:
            LOGGER.info("Starting without any initial_opsim visits.")

    # Convert opsim visits to ObservationArray and feed the scheduler.
    if initial_opsim is not None and len(initial_opsim) > 0:
        q = initial_opsim.query("observationStartMJD <= @day_obs_time.mjd")
        if len(q) == 0:
            # If we have now excluded all visits, then don't try to add.
            LOGGER.warning(
                f"No visits in initial_opsim before {day_obs_time.mjd}. Skipping add to scheduler."
            )
            return scheduler, initial_opsim, nside
        sch_obs = SchemaConverter().opsimdf2obs(q)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            scheduler.add_observations_array(sch_obs)
    return scheduler, initial_opsim, nside


def setup_scheduler_from_snapshot(
    time: Time, tokenfile: str | None = None, site: str = "usdf"
) -> tuple[CoreScheduler, Conditions, int]:
    """Set up the survey scheduler from a snapshot.

    Fetches the most recent snapshot before `time`.


    Parameters
    ----------
    time
        Search for the most recent snapshot from MAINTEL queue,
        prior to `time`.
    tokenfile
        Path to the RSP tokenfile.
        See also `rubin_nights.connections.get_access_token`.
        Default None will use `ACCESS_TOKEN` environment variable.
    site
        Which EFD and S3 site to query and fetch the snapshot from.
        Typically "usdf" but could be "summit".

    Returns
    -------
    scheduler, summit_conditions, nside : `CoreScheduler`, `Conditions`, `int`
        The configured scheduler, the `Conditions` at the time of the
        snapshot, and the nside of the scheduler.
    """
    efd_client = get_endpoints(tokenfile=tokenfile, site=site)["efd"]
    topic = "lsst.sal.Scheduler.logevent_largeFileObjectAvailable"
    snapshots = efd_client.select_top_n(topic, ["url"], num=1, time_cut=time, index=1)
    uri = snapshots["url"].iloc[-1]
    LOGGER.info(f"Fetching snapshot {uri} from {site}")
    if site == "summit":
        at_usdf = False
    else:
        at_usdf = True
    scheduler, summit_conditions, last_targets = rn_lfa.get_scheduler_snapshot(uri, at_usdf=at_usdf)
    # Check that these are the right kind of things
    assert isinstance(scheduler, CoreScheduler)
    assert isinstance(summit_conditions, Conditions)
    nside = scheduler.nside
    return scheduler, summit_conditions, nside


def setup_band_scheduler() -> DateSwapBandScheduler:
    """Configure and return the DateSwapBandScheduler.

    This tracks the actual and future planned summit band swaps.

    Returns
    -------
    band_scheduler : `DataSwapBandScheduler`
        The configured band scheduler.
    """
    # Set up the filter scheduler.
    # Follow summit schedule in confluence + `Filter swap` in jira.
    # https://rubinobs.atlassian.net/wiki/spaces/CAM
    # #  /pages/702939386/Filter+Swap+planning (confluence).
    # See also slack, #cam-filter-exchange
    upcoming_schedule = {
        "2025-10-22": ["g", "r", "i", "z"],
        "2025-10-25": ["u", "g", "r", "i", "z"],
        "2025-10-28": ["g", "r", "i", "z", "y"],
        "2025-11-11": ["u", "g", "r", "i", "z"],
        "2025-11-25": ["g", "r", "i", "z", "y"],
        "2025-12-09": ["u", "g", "r", "i", "z"],
        "2025-12-23": ["g", "r", "i", "z", "y"],
        "2026-01-13": ["u", "g", "r", "i", "z"],
        "2026-01-27": ["g", "r", "i", "z", "y"],
        "2026-03-10": ["u", "g", "r", "i", "z"],
        "2026-04-21": ["g", "r", "i", "z", "y"],
        "2026-05-12": ["u", "g", "r", "i", "z"],
        "2026-05-26": ["g", "r", "i", "z", "y"],
        "2026-06-09": ["u", "g", "r", "i", "z"],
        "2026-10-18": ["g", "r", "i", "z", "y"],
        "2026-10-27": ["u", "g", "r", "i", "z"],
        "2026-11-17": ["g", "r", "i", "z", "y"],
        "2026-12-01": ["u", "g", "r", "i", "z"],
        "2026-12-15": ["g", "r", "i", "z", "y"],  # may add u swap
        "2027-01-28": ["u", "g", "r", "i", "z"],
        "2027-02-11": ["g", "r", "i", "z", "y"],
        "2027-03-02": ["u", "g", "r", "i", "z"],
        "2027-03-16": ["g", "r", "i", "z", "y"],
        "2027-03-30": ["u", "g", "r", "i", "z"],
        "2027-04-13": ["g", "r", "i", "z", "y"],
        "2027-04-27": ["u", "g", "r", "i", "z"],
        "2027-05-11": ["g", "r", "i", "z", "y"],
        "2027-05-27": ["u", "g", "r", "i", "z"],
        "2027-06-10": ["g", "r", "i", "z", "y"],
        "2027-06-24": ["u", "g", "r", "i", "z"],
        "2027-07-08": ["g", "r", "i", "z", "y"],
        "2027-07-27": ["u", "g", "r", "i", "z"],
        "2027-08-10": ["g", "r", "i", "z", "y"],
        "2027-08-24": ["u", "g", "r", "i", "z"],
        "2027-09-07": ["g", "r", "i", "z", "y"],
        "2027-09-21": ["u", "g", "r", "i", "z"],
        "2027-10-05": ["g", "r", "i", "z", "y"],
        "2027-10-21": ["u", "g", "r", "i", "z"],
        "2027-11-04": ["g", "r", "i", "z", "y"],
        "2027-11-23": ["u", "g", "r", "i", "z"],
        "2027-12-07": ["g", "r", "i", "z", "y"],
        "2027-12-21": ["u", "g", "r", "i", "z"],
        "2028-01-04": ["g", "r", "i", "z", "y"],
    }
    end_date = Time("2028-01-05T12:00:00")
    LOGGER.info(f"Set up band scheduler through {end_date.iso}")
    band_scheduler = DateSwapBandScheduler(
        swap_schedule=upcoming_schedule,
        end_date=end_date,
        backup_band_scheduler=SimpleBandSched(illum_limit=40),
    )
    return band_scheduler


def setup_observatory(
    day_obs: int,
    nside: int = DEFAULT_NSIDE,
    add_downtime: bool = False,
    add_clouds: bool = False,
    cloud_offset_year: int = 0,
    cloud_db: str | None = None,
    seeing: float | None = None,
    real_downtime: bool = False,
    downtime_start_day_obs: int | None = None,
    initial_opsim: pd.DataFrame | None = None,
    too_server: SimTargetooServer | None = None,
    baseline_observatory: bool = False,
    survey_start_mjd: float = SURVEY_START_MJD,
    tokenfile: str | None = None,
    site: str = "usdf",
    add_planned_downtime: bool = True,
    add_other_downtime: bool = True,
    add_engineering_downtime: bool = True,
    add_unscheduled_downtime: bool = True,
    add_fault_downtime: bool = True,
) -> tuple[ModelObservatory, dict]:
    """Set up the model observatory.

    Parameters
    ----------
    day_obs
        The day_obs of the start of the simulation.
    nside
        The HEALpix nside value for the model observatory and scheduler.
    add_downtime
        If False, will not add any random downtime to the model observatory.
        If True, then scheduled and unscheduled downtime will be added,
        of the types selected by the ``add_*_downtime`` flags below.
        For prenight simulations, this should probably be False.
        For full simulations, this should be True.
    add_clouds
        If True, will add cloud downtime to the model observatory.
        If False, will not add cloud downtime and use 'ideal' (no) clouds.
        For prenight simulations, this should be False.
        For full simulations, this should probably be True.
    cloud_offset_year
        If add_clouds is true, this will enable an offset from the
        default year.
        The 1997 El Nino year is an offset of 22, 1982 is an offset of 7.
    cloud_db
        If not None, this will be used as the cloud databse path.
        If None, the standard cloud model database will be used.
    seeing
        Set the seeing to a single value (float) or use seeing distribution
        (if None).
        For full simulations, this should be None.
        For prenight simulations - it depends. If we have an estimate
        of the seeing expected for the night, it may be useful to set a value.
    real_downtime
        A boolean flag to determine whether to rewrite the downtime
        before day_obs of initial_opsim into the actual uptime for visits
        or not. If True, initial_opsim must not be None.
    downtime_start_day_obs
        The day_obs to start generating additional simulated downtime.
        Set this value to control the swap between real_downtime and
        simulated downtime, when add_downtime is True.
        If None, and real_downtime is False, this will be set to day_obs.
        If None, and real_downtime is True, this will be set to the end of
        the initial_opsim database.
    initial_opsim
        Dataframe of opsim-formatted visits to use to define the uptime
        of the observatory, if `real_downtime` is True.
    too_server
        A `SimTargetooServer` wrapping a list of TargetoO
        (target of opportunity) events.
    baseline_observatory
        If True, set up an observatory to mimic baseline_v5.1 simulation.
        If False (default), set up an observatory to mimic summit performance.
    survey_start_mjd
        The nominal start of the survey. Can be derived from the scheduler.
        Here, used to help set up the downtime models.
    tokenfile
        Path to the RSP tokenfile.
        See also `rubin_nights.connections.get_access_token`.
        Default None will use `ACCESS_TOKEN` environment variable.
    site
        Which EFD and S3 site to query and fetch the snapshot from.
        Typically "usdf" but could be "summit".
    add_planned_downtime
        Include the planned maintenance shutdowns.
        This and the other flags for each type of downtime only apply
        if add_downtime is True.
    add_other_downtime
        Include other known downtime, such as weather.
    add_engineering_downtime
        Include the regular engineering nights and part-nights.
    add_unscheduled_downtime
        Include the unplanned long (whole night) downtime from
        `rubin_scheduler.site_models.UnscheduledDowntimeData`.
    add_fault_downtime
        Include the unplanned short faults within each night.

    Returns
    -------
    observatory, survey_info : `ModelObservatory`, `dict`
        The configured observatory along with the dictionary containing
        additional information on how the observatory was configured,
        as created by `lsst_support.survey_times`.
    """
    # Find the survey information - survey start, downtime simulation ..
    if real_downtime:
        if initial_opsim is None:
            raise ValueError("If real_downtime is True, initial_opsim must be provided.")

    # Downtime_start_day_obs == day to start *simulated* downtime
    if downtime_start_day_obs is None:
        # So if it is not set, figure out when it should be
        if real_downtime is False:
            # Start first sim day if we're not using real downtime
            downtime_start_day_obs = day_obs
        else:
            # Start last real data day if we're using real downtime
            q: pd.DataFrame = initial_opsim
            t_last_visit = Time(int(q.obs_end_mjd.max() - 0.5), format="mjd", scale="tai")
            downtime_start_day_obs = t_last_visit.iso[0:10].replace("-", "")

    survey_info = lsst_support.survey_times(
        downtime_start_day_obs=downtime_start_day_obs,
        add_downtime=add_downtime,
        real_downtime=real_downtime,
        visits=initial_opsim,
        survey_start_mjd=survey_start_mjd,
        add_planned_downtime=add_planned_downtime,
        add_other_downtime=add_other_downtime,
        add_engineering_downtime=add_engineering_downtime,
        add_unscheduled_downtime=add_unscheduled_downtime,
        add_fault_downtime=add_fault_downtime,
    )
    survey_info["nside"] = nside

    # This isn't strictly necessary for survey_info but adds useful
    # potential footprint information for plotting purposes
    survey_info.update(lsst_support.survey_footprint(nside=nside))

    # Now that we have downtime, set up model observatory.
    if baseline_observatory:
        # Now that we have downtime, set up model observatory.
        observatory = lsst_support.setup_observatory_simulation(
            survey_info,
            seeing=seeing,
            add_clouds=add_clouds,
            cloud_offset_year=cloud_offset_year,
            cloud_db=cloud_db,
            too_server=too_server,
        )
        LOGGER.info("Set up baseline observatory.")
    else:
        # summit observatory
        observatory = lsst_support.setup_observatory_summit(
            survey_info,
            seeing=seeing,
            add_clouds=add_clouds,
            cloud_offset_year=cloud_offset_year,
            cloud_db=cloud_db,
            too_server=too_server,
            time_setup=rn_dayobs.day_obs_to_time(day_obs),
            efd_client=get_endpoints(tokenfile=tokenfile, site=site).get("efd", None),
        )
        LOGGER.info("Set up summit observatory.")

    return observatory, survey_info


def update_scheduler_start(
    scheduler: CoreScheduler,
    initial_opsim: pd.DataFrame,
    day_obs: int,
    run_no_downtime: bool = False,
    start_after_last_visit: bool = False,
    start_from_snapshot: bool = False,
    summit_conditions: Conditions | None = None,
) -> tuple[float, CoreScheduler]:
    """Update the starting time and state of the scheduler.

    This is intended to match summit conditions within a night.
    For bulk updates of the scheduler during long-term simulations,
    look at `rubin_scheduler.scheduler.restore_scheduler` instead.

    Parameters
    ----------
    scheduler
        The scheduler to update with new observations if relevant.
    initial_opsim
        The opsim-formatted dataframe of observations.
        This should include all observations, including observations occurring
        after the day_obs of the start of the simulation.
    day_obs
        The day_obs of the night to start the simulation.
    run_no_downtime
        Flag indicating whether or not to run the simulation with downtime.
        If True, start at sunset. If False, advance simulation start time to
        the first acquired visit.
    start_after_last_visit
        Flag indicating whether or not to add the already-acquired visits to
        the scheduler history and then start the simulation after the
        last acquired visit. If True, advance simulation start time to the
        end of the last acquired visit.
    start_from_snapshot
        Flag indicating whether the scheduler was originally from a snapshot
        or not. Handles acquired visits differently, as well as the time
        update.
    summit_conditions
        The conditions object from the snapshot. Required,
         if start_from_snapshot is True. Otherwise not necessary.

    Returns
    -------
    start_mjd, scheduler : `float`, `CoreScheduler`
        Returns the time that the simulation should start at (for run_sim),
        and the scheduler object, potentially updated with additional acquired
        visits.
    """
    # This is intended for updating the scheduler to the current time
    # with the currently obtained observations WITHIN AN ONGOING NIGHT.

    # Determine what *time* we should try to start the simulation.

    # Start with a minimum value - just before -12 deg sunset
    sunset, sunrise = rn_dayobs.day_obs_sunset_sunrise(day_obs, sun_alt=-12)
    start_mjd = sunset.mjd - 0.1 / 24
    tnow = Time.now().mjd

    if run_no_downtime:
        # This flag means run with no downtime or delay, start at sunset.
        # We should already have turned off start_after_last_visit
        # and snapshot max time should have been set prior to sunset.
        start_mjd = sunset.mjd - 0.1 / 24
        LOGGER.info(
            f"Starting just prior to sunset {Time(start_mjd, format='mjd', scale='tai').iso} "
            f"with no delay or downtime."
        )

    if not run_no_downtime:
        # This flag means include downtime or delays.
        # Check what time the first science visit occurred - start there
        night_visits = initial_opsim.query("day_obs == @day_obs")
        if len(night_visits) > 0:
            start_mjd = night_visits.observationStartMJD.min()
            LOGGER.info(
                f"Updating to the time of the first science visit, "
                f"{Time(start_mjd, format='mjd', scale='tai').iso}"
            )
        # This handles a special case where we have not had any
        # science visits yet, but are still within the current night -
        # skip to the current time.
        elif tnow > start_mjd and tnow < sunrise.mjd:
            start_mjd = tnow
            LOGGER.info(f"Updated to current time {Time(start_mjd, format='mjd', scale='tai').iso}")

    if start_from_snapshot:
        # This flag means we initialized the scheduler from a snapshot.
        # Update to the snapshot time if it's after sunset.
        # This requires the Conditions object from the snapshot.
        if summit_conditions is None:
            raise ValueError("summit_conditions must be provided if start_from_snapshot is True.")
        if summit_conditions.mjd > start_mjd:
            start_mjd = summit_conditions.mjd
            LOGGER.info(f"Updating to snapshot time {Time(start_mjd, format='mjd', scale='tai').iso}")

    if start_after_last_visit:
        # This flag means we should move to the last acquired visit,
        # adding the already-acquired visits to the scheduler history and
        # resetting the time to the last visit time.
        # Which visits to add depends on if we started from a snapshot or
        # directly from the configuration.
        if start_from_snapshot:
            # Snapshots will already have most of the acquired history.
            additional_visits = initial_opsim.query(
                "observationStartMJD >= @summit_conditions.mjd and day_obs == @day_obs"
            )
            LOGGER.info(f"Adding {len(additional_visits)} visits to the snapshot")
        else:
            additional_visits = initial_opsim.query("day_obs == @day_obs")
            LOGGER.info(f"Adding {len(additional_visits)} visits to scheduler to reach last visit.")

        if len(additional_visits) > 0:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                add_obs = SchemaConverter().opsimdf2obs(additional_visits)
            try:
                scheduler.add_observations_array(add_obs)
            except AttributeError as e:
                if start_from_snapshot:
                    LOGGER.error(
                        "Error adding observations - "
                        "summit snapshot likely incompatible with imported rubin_scheduler version"
                    )
                else:
                    LOGGER.error("Error adding observations")
                raise e

            # Update to last visit time
            start_mjd = additional_visits.observationStartMJD.max()
            LOGGER.info(f"Updated to last visit time {Time(start_mjd, format='mjd', scale='tai').iso}")
        # start at least after last visit, but also don't start before 'now'
        if tnow > start_mjd:
            start_mjd = tnow
            LOGGER.info(f"Updated to current time {Time(start_mjd, format='mjd', scale='tai').iso}")

    return start_mjd, scheduler


def run_sim(
    scheduler: CoreScheduler,
    band_scheduler: DateSwapBandScheduler,
    observatory: ModelObservatory,
    survey_info: dict,
    day_obs: int,
    sim_nights: int | None = None,
    anomalous_overhead_func: Any | None = None,
    keep_rewards: bool = False,
    delay: float = 0,
) -> tuple[np.recarray, CoreScheduler, ModelObservatory, pd.DataFrame, pd.DataFrame, dict]:
    """Run the (already set up) scheduler and observatory for
    the appropriate length of time.

    Parameters
    ----------
    scheduler
        The CoreScheduler, ready to run the simulation with previous visits,
        if applicable.
    band_scheduler
        The Band swap scheduler.
    observatory
        The ModelObservatory, configured to run the simulation.
    survey_info
        Dictionary containing survey_start and (potentially) survey_end
        astropy Time dates. Returned from `sv_support.survey_times`.
    day_obs
        The integer day_obs on which to start the simulation.
    sim_nights
        The number of nights to run the simulation. If None, then run
        to the end of survey specified in survey_info.
    anomalous_overhead_func
        A function or callable object that takes the visit time and slew time
        (in seconds) as argument, and returns and additional offset (also
        in seconds) to be applied as additional overhead between exposures.
        Defaults to None.
    keep_rewards
        If True, will compute and return rewards.
    delay
        Number of minutes by which simulated observing should be delayed.

    Returns
    -------
    sim_observations, scheduler, observatory, rewards, obs_rewards, survey_info

    """
    # Start at dayobs sunset minus a tiny bit of time
    # (ensure band scheduler changes if needed and that we start on time)
    day_obs_str = rn_dayobs.day_obs_int_to_str(day_obs)
    day_obs_time = Time(f"{day_obs_str}T12:00:00", format="isot", scale="utc")

    observer = Observer(Site("LSST").to_earth_location())
    sunset = Time(
        observer.sun_set_time(day_obs_time, which="next", horizon=-6 * u.deg),
        format="jd",
    )

    # If a delay is requested, set the delay relative to 12 degree twilight.
    # This might not always be correct. Ideally, we might need to start with a
    # mini-simulation to test where the first visit comes out without a delay,
    # then follow it with a second sim starting delayed relative to that.
    # Note that downtimes may have a built-in delay to match observed starts.
    if delay > 0:
        nominal_start = Time(
            observer.sun_set_time(day_obs_time, which="next", horizon=-12 * u.deg),
            format="jd",
        ).mjd
        sim_start = nominal_start + delay / (24.0 * 60.0)
    else:
        sim_start = sunset.mjd - 15 / 60 / 24

    if sim_nights is not None:
        # end at sunrise after sim_nights
        end_time = day_obs_time + TimeDelta(sim_nights, format="jd")
        sunrise = Time(
            observer.sun_rise_time(end_time, which="previous", horizon=-6 * u.deg),
            format="jd",
        )
        sim_end = sunrise.mjd
    else:
        # end at end of survey
        sim_end = survey_info["survey_end"].mjd

    # Set observatory MJD
    observatory.mjd = sim_start

    # The scheduler is noisy.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vals = sim_runner(
            observatory,
            scheduler,
            band_scheduler=band_scheduler,
            sim_start_mjd=sim_start,
            sim_duration=sim_end - sim_start,
            record_rewards=keep_rewards,
            verbose=True,
            anomalous_overhead_func=anomalous_overhead_func,
        )
    # Separate outputs.
    observatory = vals[0]
    scheduler = vals[1]
    sim_observations = vals[2]
    if len(vals) == 5:
        rewards = vals[3]
        obs_rewards = vals[4]
    else:
        rewards = []
        obs_rewards = []

    return sim_observations, scheduler, observatory, rewards, obs_rewards, survey_info


def summit_database_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Create an update for the summit sqlite database")
    parser.add_argument("file_name", type=str, help="Name of opsim db file to write.")
    parser.add_argument("token_file", type=str, help="File with USDF access token")
    parser.add_argument(
        "--site", type=str, default="usdf", help="site of consdb to query (usdf, usdf-dev, or summit)"
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)

    file_name = args.file_name
    token_file = args.token_file
    site = args.site

    # Always fetch up to and including today
    day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.tomorrow_day_obs())
    visits = fetch_previous_visits(day_obs, token_file, site=site, fetch_with_tap=False)

    sc = SchemaConverter()
    if visits is None:
        # Make an empty pd.DataFrame with opsim column names and types.
        visits = sc.obs2opsim(ObservationArray()[0:0])
    else:
        # Remove extra columns by round-tripping through SchemaConverter
        vobs = sc.opsimdf2obs(visits)
        visits = sc.obs2opsim(vobs)

    # Summit (as of cycle 43 / Feb 26, 2026) needs 'note'
    # in addition to 'scheduler_note' (is dropped at obs2opsim step).
    visits["note"] = visits.scheduler_note.copy()

    with sqlite3.connect(file_name) as connection:
        visits.to_sql("observations", connection, index=False)

    return 0


def fetch_lsst_visits_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Query the consdb for completed LSST visits")
    parser.add_argument("file_name", type=str, help="Name of opsim db file to write.")
    parser.add_argument("day_obs", type=int, help="Day_obs before which to query.")
    parser.add_argument("token_file", type=str, help="files with USDF access token")
    parser.add_argument(
        "--site", type=str, default="usdf", help="site of consdb to query (usdf, usdf-dev, or summit)"
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)

    day_obs = args.day_obs
    file_name = args.file_name

    visits = fetch_previous_visits(day_obs, tokenfile=args.token_file, site=args.site, fetch_with_tap=False)
    if visits is None:
        # Make an empty pd.DataFrame with opsim column names and types.
        visits = SchemaConverter().obs2opsim(ObservationArray()[0:0])

    with sqlite3.connect(file_name) as connection:
        visits.to_sql("observations", connection, index=False)

    return 0


def make_lsst_scheduler_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Create a pickle of an LSST scheduler")
    parser.add_argument("file_name", type=str, help="Name of pickle file to write.")
    parser.add_argument("day_obs", type=str, help="day_obs to query")
    parser.add_argument("token_file", type=str, help="files with USDF access token")
    parser.add_argument(
        "--site", type=str, default="usdf", help="site of consdb to query (usdf, usdf-dev, or summit)"
    )
    parser.add_argument("--opsim", type=str, default="", help="Name of opsim visits file to load.")
    parser.add_argument(
        "--clone_path",
        type=str,
        default="ts_config_scheduler",
        help="Clone the configuration repo here.",
    )
    parser.add_argument(
        "--config_version", type=str, default="", help="Use a specific version of the configuration repo."
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)

    opsim_fname = args.opsim
    if len(opsim_fname) == 0:
        opsim_fname = None
    scheduler_fname = args.file_name

    # Find what version of ts_config_scheduler was in use
    # (note we already hard-code rubin_scheduler and ts_fbs_utils)
    versions = get_summit_versions(args.day_obs, tokenfile=args.token_file, site=args.site)
    checkout_version = versions["config_version"]
    if args.config_version != "":
        checkout_version = args.config_version
    # Clone ts_config_scheduler
    get_config_repo(ts_config_scheduler_commit=checkout_version, clone_path=args.clone_path)
    # And find the configuration script paths
    config_paths = parse_config_yaml(
        clone_path=args.clone_path,
        config_yaml_root=versions["config_yaml_root"],
        config_yaml=versions["config_yaml"],
    )

    scheduler, initial_opsim, nside = setup_scheduler(
        config_script_path=config_paths["config_script_path"],
        config_ddf_script_path=config_paths["config_ddf_script_path"],
        day_obs=args.day_obs,
        opsim_filename=opsim_fname,
    )

    # Save to a pickle
    with open(scheduler_fname, "wb") as sched_io:
        pickle.dump(scheduler, sched_io)

    print("SCHEDULER_CONFIG: ", config_paths["config_script_path"])
    return 0


def make_auxtel_scheduler_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Create a pickle of an LSST AuxTel scheduler")
    parser.add_argument("file_name", type=str, help="Name of pickle file to write.")
    parser.add_argument("day_obs", type=str, help="day_obs to query")
    parser.add_argument("token_file", type=str, help="files with USDF access token")
    parser.add_argument(
        "--site", type=str, default="usdf", help="site of consdb to query (usdf, usdf-dev, or summit)"
    )
    parser.add_argument("--opsim", type=str, default="", help="Name of opsim visits file to load.")
    parser.add_argument(
        "--clone_path",
        type=str,
        default="ts_config_scheduler",
        help="Clone the configuration repo here.",
    )
    parser.add_argument(
        "--config_version", type=str, default="", help="Use a specific version of the configuration repo."
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)

    opsim_fname = args.opsim
    if len(opsim_fname) == 0:
        opsim_fname = None
    scheduler_fname = args.file_name

    # Find what version of ts_config_scheduler was in use
    # (note we already hard-code rubin_scheduler and ts_fbs_utils)
    versions = get_summit_versions(
        args.day_obs, tokenfile=args.token_file, site=args.site, telescope="auxtel"
    )
    checkout_version = versions["config_version"]
    if args.config_version != "":
        checkout_version = args.config_version
    # Clone ts_config_scheduler
    get_config_repo(ts_config_scheduler_commit=checkout_version, clone_path=args.clone_path)
    # And find the configuration script paths
    config_paths = parse_config_yaml(
        clone_path=args.clone_path,
        config_yaml_root=versions["config_yaml_root"],
        config_yaml=versions["config_yaml"],
        telescope="auxtel",
    )

    scheduler, initial_opsim, nside = setup_scheduler(
        config_script_path=config_paths["config_script_path"],
        config_ddf_script_path=config_paths["config_ddf_script_path"],
        day_obs=args.day_obs,
        opsim_filename=opsim_fname,
    )

    # Save to a pickle
    with open(scheduler_fname, "wb") as sched_io:
        pickle.dump(scheduler, sched_io)

    print("SCHEDULER_CONFIG: ", config_paths["config_script_path"])
    return 0


def make_model_observatory_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Create a pickle of a model observatory")
    parser.add_argument("file_name", type=str, help="Name of pickle file to write.")
    parser.add_argument("day_obs", type=str, help="day_obs for simulation start")
    parser.add_argument("token_file", type=str, help="files with USDF access token")
    parser.add_argument(
        "--site", type=str, default="usdf", help="site of consdb to query (usdf, usdf-dev, or summit)"
    )
    parser.add_argument("--nside", type=int, default=32, help="nside for the model observatory")
    parser.add_argument(
        "--include-downtime",
        action="store_true",
        dest="include_downtime",
        help="Include scheduled and unscheduled downtime",
    )
    parser.add_argument(
        "--seeing", type=float, default=0, help="Use a fixed value for the atmospheric seeing"
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)

    observatory_fname = args.file_name
    nside = args.nside
    if args.include_downtime:
        add_downtime = True
    else:
        add_downtime = False
    seeing = None if args.seeing == 0 else args.seeing

    observatory, survey_info = setup_observatory(
        day_obs=args.day_obs,
        nside=nside,
        add_downtime=add_downtime,
        add_clouds=False,
        seeing=seeing,
        real_downtime=False,
        tokenfile=args.token_file,
        site=args.site,
    )

    # Save to a pickle
    with open(observatory_fname, "wb") as observatory_io:
        pickle.dump(observatory, observatory_io)

    return 0


def make_band_scheduler_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Create a pickle of a band scheduler")
    parser.add_argument("file_name", type=str, help="Name of pickle file to write.")
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)
    file_name = args.file_name

    band_scheduler = setup_band_scheduler()

    with open(file_name, "wb") as bs_io:
        pickle.dump(band_scheduler, bs_io)

    return 0


def run_lsst_sim_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Run a simulation.")
    parser.add_argument("scheduler", type=str, help="scheduler pickle file.")
    parser.add_argument("observatory", type=str, help="model observatory pickle file.")
    parser.add_argument(
        "initial_opsim", type=str, help="initial opsim database to include with the new simulated visits"
    )
    parser.add_argument("day_obs", type=int, help="start day obs.")
    parser.add_argument("sim_nights", type=int, help="number of nights to run.")
    parser.add_argument("run_name", type=str, help="Run (also db output) name.")
    parser.add_argument("--keep_rewards", action="store_true", help="Compute rewards data.")
    parser.add_argument("--telescope", type=str, default="simonyi", help="The telescope simulated.")
    parser.add_argument("--label", type=str, default="", help="The tags on the simulation.")
    parser.add_argument("--delay", type=float, default=0.0, help="Minutes after nominal to start.")
    parser.add_argument("--anom_overhead_scale", type=float, default=0.0, help="scale of scatter in the slew")
    parser.add_argument(
        "--anom_overhead_seed",
        type=int,
        default=1,
        help="random number seed for anomalous scatter in overhead",
    )
    parser.add_argument("--tags", type=str, default="", nargs="*", help="The tags on the simulation.")
    parser.add_argument("--results", type=str, default="", help="Results directory.")
    parser.add_argument(
        "--anom_overhead_scatter", type=float, default=0.0, help="absolute scatter in the overhead"
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)
    if args.tags == "":
        args.tags = []

    with open(args.scheduler, "rb") as sched_io:
        scheduler = pickle.load(sched_io)

    with open(args.observatory, "rb") as obsv_io:
        observatory = pickle.load(obsv_io)

    band_scheduler = setup_band_scheduler()

    initial_opsim = None
    if len(args.initial_opsim) > 0:
        converter = SchemaConverter()
        initial_obs = converter.opsim2obs(args.initial_opsim)
        initial_opsim = converter.obs2opsim(initial_obs)

    day_obs = args.day_obs
    sim_nights = args.sim_nights
    run_name = args.run_name
    results_dir = args.results
    keep_rewards = args.keep_rewards
    tags = args.tags
    label = args.label
    telescope = args.telescope
    delay = args.delay
    anom_overhead_scale = args.anom_overhead_scale
    anom_overhead_scatter = args.anom_overhead_scatter
    anom_overhead_seed = args.anom_overhead_seed

    anomalous_overhead_func: Callable | None = None
    anom_overhead_args = {}
    if anom_overhead_scale != 0.0:
        anom_overhead_args["slew_scale"] = anom_overhead_scale
    if anom_overhead_scatter != 0.0:
        anom_overhead_args["scatter_kwargs"] = {"scale": anom_overhead_scatter}
    if len(anom_overhead_args) > 0:
        anom_overhead_args["seed"] = anom_overhead_seed
        anomalous_overhead_func = AnomalousOverheadFunc(**anom_overhead_args)

    if keep_rewards:
        scheduler.keep_rewards = keep_rewards

    survey_info = lsst_support.survey_times(add_downtime=False, downtime_start_day_obs=day_obs)

    LOGGER.info("Starting simulation")
    observations, scheduler, observatory, rewards, obs_rewards, survey_info = run_sim(
        scheduler=scheduler,
        band_scheduler=band_scheduler,
        observatory=observatory,
        survey_info=survey_info,
        day_obs=day_obs,
        sim_nights=sim_nights,
        anomalous_overhead_func=anomalous_overhead_func,
        keep_rewards=keep_rewards,
        delay=delay,
    )
    LOGGER.info("Simulation complete.")

    if len(results_dir) > 0:
        data_path = make_sim_data_dir(
            observations,
            rewards if keep_rewards else None,
            obs_rewards if keep_rewards else None,
            in_files={"scheduler": args.scheduler, "observatory": args.observatory},
            tags=tags,
            label=label,
            opsim_metadata={"telescope": telescope},
            data_path=results_dir,
        )
        LOGGER.info(f"Wrote results to directory: {data_path.name}")

    else:
        _ = lsst_support.save_opsim(observatory, observations, initial_opsim, run_name + ".db")

    return 0
