import logging
import sqlite3
import warnings
from importlib import resources

import astropy
import numpy as np
import numpy.typing as npt
import pandas as pd
import rubin_nights.dayobs_utils as rn_dayobs
import yaml
from astropy.time import Time, TimeDelta
from erfa import ErfaWarning
from rubin_nights import observatory_status
from rubin_nights.influx_query import InfluxQueryClient
from rubin_scheduler.scheduler.model_observatory import ModelObservatory, tma_movement
from rubin_scheduler.scheduler.utils import (
    ObservationArray,
    SchemaConverter,
    SimTargetooServer,
    get_current_footprint,
    run_info_table,
)
from rubin_scheduler.site_models import (
    Almanac,
    ConstantSeeingData,
    SeeingModel,
    UnscheduledDowntimeData,
)
from rubin_scheduler.utils import DEFAULT_NSIDE, SURVEY_START_MJD, Site

from lsst_survey_sim.slew_scatter_fits import load_slew_scatter_model

"""Module supporting the configuration of simulation inputs."""

__all__ = [
    "EXPECTED_WAIT_SETTLE",
    "CURRENT_TMA_DEFAULT",
    "OVERHEAD_SCATTER_SCALE",
    "set_sim_flags",
    "survey_footprint",
    "survey_times",
    "setup_observatory_summit",
    "setup_observatory_simulation",
    "SlewScatter",
    "SlewScatterSimple",
    "save_opsim",
]

astropy.utils.iers.conf.iers_degraded_accuracy = "ignore"

LOGGER = logging.getLogger(__name__)


# Summit slew parameters
EXPECTED_WAIT_SETTLE = 3.0
CURRENT_TMA_DEFAULT = {
    "azimuth_maxspeed": 2.0,
    "azimuth_accel": 2.0,
    "azimuth_jerk": 8.0,
    "altitude_maxspeed": 2.0,
    "altitude_accel": 2.0,
    "altitude_jerk": 8.0,
    "settle_time": EXPECTED_WAIT_SETTLE,
}
OVERHEAD_SCATTER_SCALE = 1.75

# Number of nights from the survey start which sets how the probability of
# short faults falls with time. This is 11.2 years.
FAULT_DECLINE_NIGHTS = 4087


def set_sim_flags(day_obs: int, sim_nights: int) -> dict:
    """Set some likely flags for the observatory setup, based on
    the day_obs (of the simulation start) compared to today's day_obs.

    Parameters
    ----------
    day_obs
        The YYYYMMDD of the start of the simulation.
    sim_nights
        The number of nights for which to run the simulation.

    Returns
    -------
    sim_flags :  `dict`
        Dictionary of day_obs (today, next day, sim end day)
        and associated flags for setting up the observatory
        (add_downtime, real_downtime, and add_clouds) based on the
        most likely combinations that would be useful given day_obs
        and the current (today) day_obs.
    """
    # today_dayobs is the day of today -
    # if it is larger than day_obs, then we are running in the past.
    today_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.today_day_obs())

    # Knowing the day after day_obs can be useful:
    next_day_obs_time = rn_dayobs.day_obs_to_time(day_obs) + TimeDelta(1, format="jd")
    next_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(next_day_obs_time))

    # End day of sim
    end_day_obs_time = rn_dayobs.day_obs_to_time(day_obs) + TimeDelta(sim_nights, format="jd")
    end_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(end_day_obs_time))

    # Some parameters relating to downtime setup for model observatory
    if sim_nights <= 2:
        # One or two nights, probably no downtime or clouds.
        add_downtime = False
        real_downtime = False
        add_clouds = False
        downtime_start = day_obs
        add_sim_toos = False
    else:
        # Multiple nights, probably want downtime and clouds.
        add_downtime = True
        real_downtime = True
        add_clouds = True
        downtime_start = day_obs
        add_sim_toos = True
    # But -- beyond those, if we are running in the PAST,
    # we will want to use the real on-sky time for the FBS visits.
    # This means adding downtime, using the real-downtime,
    # but not adding clouds.
    # We will also need to be careful about what data we query for
    # and what we add to the FBS.
    if day_obs < today_day_obs:
        LOGGER.info("Checking the past, will restrict uptime to time acquiring science visits")
        add_downtime = True
        real_downtime = True
        add_clouds = False
        # simulated downtime should start (by default) when real
        # data likely to end, which is tonight. Starting tomorrow would
        # count any of tonight without visits as real downtime.
        downtime_start = today_day_obs

    sim_flags = {
        "day_obs": day_obs,
        "next_day_obs": next_day_obs,
        "end_day_obs": end_day_obs,
        "downtime_start_day_obs": downtime_start,
        "today_day_obs": today_day_obs,
        "add_downtime": add_downtime,
        "real_downtime": real_downtime,
        "add_clouds": add_clouds,
        "add_sim_toos": add_sim_toos,
    }
    return sim_flags


def survey_footprint(
    nside: int = DEFAULT_NSIDE,
) -> dict[str, npt.NDArray]:
    """Simple utility to fetch the footprint and provide quick label for WFD.

    Parameters
    -----------
    nside
        The HEALpix nside for the footprint.

    Returns
    -------
    footprint_arrays : `dict` [`str`, `np.ndarray`]
        A dictionary with various pieces of footprint information.
        `footprint` contains the total footprint weights per band.
        `wfd_fp` is a True/False array of pixels in the WFD regions.
    """
    fp_array, labels = get_current_footprint(nside=nside)
    wfd_labels = ["lowdust", "euclid_overlap", "virgo", "LMC_SMC", "bulgy"]
    wfd_fp = np.isin(labels, wfd_labels)
    rolling_labels = ["lowdust", "virgo"]
    rolling_fp = np.isin(labels, rolling_labels)
    footprint_arrays = {"footprint": fp_array, "labels": labels, "wfd_fp": wfd_fp, "rolling_fp": rolling_fp}
    return footprint_arrays


def _load_downtime(filename: str | None, name: str) -> pd.DataFrame:
    """Read (full-night) downtime periods from a YAML file.

    Parameters
    ----------
    filename
        Path to the YAML file. If None, fallsback to ``data/<name>.yaml``.
    name
        If filename is None, reads ``data/<name>.yaml`` from this package.
        The name must be specified as it also describes the contents of the
        yaml file and will be checked against the contents.

    Returns
    -------
    planned_downtime : `pd.DataFrame`
        One row per period, in the order of the file, with columns
        `start` and `end` (integer day_obs), `reason`, and `start_mjd`
        and `end_mjd` (noon UTC at the start of each day_obs).

    Raises
    ------
    ValueError
        Raised if a period is not a valid pair of day_obs values, or
        does not end after it starts.
    """
    if filename is None:
        text = resources.files("lsst_survey_sim").joinpath("data", f"{name}.yaml").read_text("utf-8")
    else:
        with open(filename, encoding="utf-8") as f:
            text = f.read()
    contents = yaml.safe_load(text)
    # Check that we read the correct yaml file.
    if not isinstance(contents, dict) or name not in contents:
        raise ValueError(f"The downtime file needs a '{name}' list.")

    rows = []
    # An empty list in the YAML file is read as None.
    for period in contents[name] or []:
        try:
            start, end = period["start"], period["end"]
            start_mjd = rn_dayobs.day_obs_to_time(start).mjd
            end_mjd = rn_dayobs.day_obs_to_time(end).mjd
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"Each {name} period needs 'start' and 'end' as YYYYMMDD: {period}") from e
        if end_mjd <= start_mjd:
            raise ValueError(f"Each {name} period must end after it starts: {period}")
        rows.append((start, end, period.get("reason", ""), start_mjd, end_mjd))
    return pd.DataFrame(rows, columns=["start", "end", "reason", "start_mjd", "end_mjd"])


def survey_times(
    downtime_start_day_obs: int,
    new_downtime_ndays: float = 365.0 * 11.2,
    random_seed: int = 55,
    minutes_after_sunset12: float = 0,
    early_dome_closure: float = 0,
    add_downtime: bool = True,
    real_downtime: bool = False,
    visits: pd.DataFrame | None = None,
    survey_start_mjd: float = SURVEY_START_MJD,
    planned_downtime_file: str | None = None,
    other_downtime_file: str | None = None,
    add_planned_downtime: bool = True,
    add_other_downtime: bool = True,
    add_engineering_downtime: bool = True,
    add_unscheduled_downtime: bool = True,
    add_fault_downtime: bool = True,
) -> dict:
    """Set up basic LSST survey conditions.

    Most importantly, this includes accounting for downtime.

    Because the up/downtime could be expensive to calculate (since it
    involves masking the last hour before sunrise), specify
    `sim_length` to be the time for the desired simulation (and end
    of the calculated downtimes). This will start at downtime_dayobs_start.

    Parameters
    ----------
    downtime_start_day_obs
        Start simulating downtime in this module on downtime_start_day_obs,
        and add (new) downtime to downtime_start_day_obs + downtime_ndays.
        If real_downtime is True, the 'real' downtime (from on-sky
        availability) is used instead up to this date, or up to the last
        visit if that is later.
    new_downtime_ndays
        Generate downtime values from day_obs to day_obs + downtime_ndays.
        Use rubin_scheduler.site_models downtime models beyond this.
    random_seed
        Random value to seed the short fault downtimes with.
        A given night has the same faults for the same random_seed,
        whatever the start or length of the downtime.
    minutes_after_sunset12
        How long after -12 deg sunset to get on sky, in minutes.
        In theory, this should be 0.
        In practice, this tends to be about 10 or 20 minutes at the moment.
    early_dome_closure
        Close the dome (start downtime) `early_dome_closure` hours before
        (or after) -12-degree sunrise. (as of Dec 2025, dome closure is -12).
        In hours. Note that sim_runner's ModelObservatory will also stop
        at a pre-determined sun altitude.
    add_downtime
        If False, do not add unscheduled downtime - this still adds early
        dome closure and late-start from day_obs to downtime_ndays.
        If True, add the types of downtime selected by the flags below,
        from downtime_start_day_obs to downtime_ndays,
        generated here -(includes short downtimes and multiple per night,
        as well as early dome closures); beyond day_obs + downtime_ndays,
        the standard downtime generated by rubin_scheduler.site_models
        downtime modules is used.
    real_downtime
        Use the time the LSST FBS survey was on-sky to determine
        the downtime up to downtime_start_day_obs, or up to the last
        visit if that is later. Simulated downtime is only added after that.
        This is useful to check simulations running from the start
        of survey (without using real visits) match
        the appropriate general characteristics of the real survey to date.
        It does also give an approximately realistic view of up/down time
        prior to the current date.
    visits
        Pass in the visits from the consdb.
        Only needed if real_downtime is True.
    survey_start_mjd
        The nominal start of the survey.
        Used for standard Scheduled and UnscheduledMoreY1 downtimes
        that extend after new_downtime_ndays, and for the probability of
        short faults, which falls with time since the survey start.
    planned_downtime_file
        Path to a YAML file of planned maintenance periods, used if
        add_planned_downtime is True. If None, uses the file in this
        package, ``data/planned_downtime.yaml``.
    other_downtime_file
        Path to a YAML file of other known downtime, such as weather,
        used if add_other_downtime is True. If None, uses the file in
        this package, ``data/other_downtime.yaml``.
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
    survey_info : `dict`
        Returns a dictionary with keys containing information about the
        survey. Among others, this includes:
        `downtimes` - the downtimes to feed to the ModelObservatory.
    """
    warnings.filterwarnings("ignore", category=ErfaWarning)

    # Time limits for simulating downtime in this function.
    downtime_start = rn_dayobs.day_obs_to_time(downtime_start_day_obs)
    # Simulated downtime period,
    downtime_length = TimeDelta(new_downtime_ndays, format="jd")
    downtime_end = downtime_start + downtime_length
    # We need 'survey_start' to anchor normal rubin_scheduler Downtime
    survey_start = Time(survey_start_mjd, format="mjd", scale="utc")
    survey_end = np.max([survey_start + TimeDelta(365 * 12.2, format="jd"), downtime_end])

    count_start = downtime_start
    if visits is not None:
        # But we might need sunset/rise times earlier too, to
        # be able to split up/downtime per night.
        # Note that visits should be consdb or converted consdb -
        # so obs_end_mjd should be present regardless of name of startMJD
        if "obs_start_mjd" in visits.columns:
            obs_start_mjd_key = "obs_start_mjd"
        else:
            obs_start_mjd_key = "observationStartMJD"
        if add_downtime and real_downtime:
            visit_day_obs_start = rn_dayobs.time_to_day_obs_int(
                Time(visits[obs_start_mjd_key].min(), format="mjd", scale="tai")
            )
            if visit_day_obs_start < downtime_start_day_obs:
                count_start = rn_dayobs.day_obs_to_time(visit_day_obs_start)

    dayobsmjd = np.arange(count_start.mjd, survey_end.mjd + 0.5, 1)

    # Find sunset and sunrise info during the period of downtime to model here
    lsst_site = Site("LSST")
    almanac = Almanac(mjd_start=survey_start.mjd)

    # Start with these configured only over the downtime simulated here
    alm_start = np.where(abs(almanac.sunsets["sunset"] - count_start.mjd) < 0.5)[0][0]
    alm_end = np.where(abs(almanac.sunsets["sunset"] - downtime_end.mjd) < 0.5)[0][0]
    evening_twi = almanac.sunsets[alm_start:alm_end]["sun_n12_setting"]
    morning_twi = almanac.sunsets[alm_start:alm_end]["sun_n12_rising"]
    actual_sunsets = almanac.sunsets[alm_start:alm_end]["sunset"]
    actual_sunrises = almanac.sunsets[alm_start:alm_end]["sunrise"]

    survey_info = {
        "almanac": almanac,
        "site": lsst_site,
        "survey_start": survey_start,
        "survey_end": survey_end,
        "downtime_start": downtime_start,
        "downtime_end": downtime_end,
        "late_start": minutes_after_sunset12,
        "early_end": early_dome_closure,
    }

    # Add time limits and downtime
    # early_dome_closure is the time ahead of 12-deg sunrise to close

    # Always add dome_closure during downtime_start to downtime_end
    down_starts = morning_twi - early_dome_closure / 24
    down_ends = actual_sunrises

    # And we might as well throw in being slow on sky
    d_starts = actual_sunsets
    d_ends = evening_twi + minutes_after_sunset12 / 60 / 24

    down_starts = np.concatenate([down_starts, d_starts])
    down_ends = np.concatenate([down_ends, d_ends])

    # Generate simulated downtime
    if add_downtime:

        # Planned maintenance shutdowns, and other known downtime
        # such as weather.
        # Note that it's ok for these to start earlier than `count_start`
        known_periods: list[tuple[float, float]] = []
        if add_planned_downtime:
            planned_downtime = _load_downtime(planned_downtime_file, "planned_downtime")
            known_periods += zip(planned_downtime["start_mjd"], planned_downtime["end_mjd"])
        if add_other_downtime:
            other_downtime = _load_downtime(other_downtime_file, "other_downtime")
            known_periods += zip(other_downtime["start_mjd"], other_downtime["end_mjd"])

        # Convert to nightly downtime values, because later we
        # want to count the time per night.
        for ws, we in known_periods:
            d_starts = np.arange(ws, we, 1)
            d_ends = d_starts + 1
            down_starts = np.concatenate([down_starts, d_starts])
            down_ends = np.concatenate([down_ends, d_ends])

        if add_engineering_downtime:
            # Add engineering time -
            # first half of Tuesday and Thursday every week from
            # 20260629 to 20270301 (roughly - extended due to storm),
            # leaving out any nights before downtime_start.
            # There are no dates if downtime_start is after the end.
            eng_start = max(downtime_start, rn_dayobs.day_obs_to_time(20260629))
            eng_end = rn_dayobs.day_obs_to_time(20270301)
            dates = pd.date_range(
                start=pd.Timestamp(eng_start.iso),
                end=pd.Timestamp(eng_end.iso),
                freq="D",
            )
            # Filter for Tuesdays (1) and Thursdays (3)
            eng_nights = dates[dates.weekday.isin([1, 3])]
            eng_night_starts = Time(eng_nights.to_numpy(), format="datetime64").mjd
            eng_night_ends = eng_night_starts + 0.7
            down_starts = np.concatenate([down_starts, eng_night_starts])
            down_ends = np.concatenate([down_ends, eng_night_ends])
            # But add some extra nights in case of weather
            # (should reprogram in sims as a survey to handle rescheduling)
            eng_nights = dates[dates.weekday.isin([4])]
            eng_night_starts = Time(eng_nights.to_numpy(), format="datetime64").mjd
            eng_night_ends = eng_night_starts + 0.6
            down_starts = np.concatenate([down_starts, eng_night_starts])
            down_ends = np.concatenate([down_ends, eng_night_ends])

            # Add long-term engineering time - 1 night every 25 nights,
            # counted from the end of the part-nights above, so that they
            # are the same nights whatever the downtime_start.
            eng_nights = np.arange(eng_end.mjd + 1, survey_end.mjd, 25)
            eng_nights = eng_nights[eng_nights >= downtime_start.mjd]
            down_starts = np.concatenate([down_starts, eng_nights])
            down_ends = np.concatenate([down_ends, eng_nights + 0.99])

        if add_fault_downtime:
            # Add random fault time.
            # Generate downtimes during downtime_start to downtime_end
            n_cycles = 3
            night_start = evening_twi
            night_end = morning_twi - early_dome_closure / 24.0

            # Seed the random numbers for each night with its date, so that
            # a night has the same faults for any downtime_start or length.
            # Night is the integer MJD of the day_obs (noon UTC start).
            nights = np.floor(night_start - 0.5).astype(int)
            rngs = [np.random.default_rng(seed=[random_seed, night]) for night in nights]
            # Random values are in arrays of [night, cycle].
            thresholds = np.array([rng.random(n_cycles) for rng in rngs])
            # Reduced downtime to better match current (20260101)
            # distribution
            times_down = np.array([rng.gumbel(loc=0.3, scale=0.5, size=n_cycles) for rng in rngs])  # hours
            start_fractions = np.array([rng.random(n_cycles) for rng in rngs])

            # The probability of downtime falls with time since survey_start
            x = nights - np.floor(survey_start.mjd - 0.5)
            y = np.maximum(FAULT_DECLINE_NIGHTS - x - 500, 0) ** 2 / FAULT_DECLINE_NIGHTS**2
            lower_limit = 0.1
            prob_down = np.clip(y, lower_limit, 1)

            # Add random periods of downtime within each night,
            # Similar to the unscheduled downtime in Y1 of
            # UnscheduledDowntimeMoreY1Data but more frequent + shorter
            random_downtime = 0
            for count in range(n_cycles):
                time_down = np.where(times_down[:, count] < 0, 0, times_down[:, count])
                # apply probability of having downtime or not -
                # But always at least 2 minutes for each cycle of 'count'
                time_down = np.where(prob_down >= thresholds[:, count], time_down, 2 / 60)
                avail_in_night = (night_end - night_start) * 24
                time_down = np.where(time_down >= avail_in_night, avail_in_night, time_down)
                time_down = np.where(time_down <= 0, 3 / 60, time_down)
                latest_start = night_end - time_down / 24
                d_starts = night_start + start_fractions[:, count] * (latest_start - night_start)
                d_ends = d_starts + time_down / 24.0
                random_downtime += ((d_ends - d_starts) * 24).sum()
                # night_hours = avail_in_night.sum()
                # print(
                #     "cycle",
                #     count,
                #     random_downtime,
                #     night_hours,
                #     random_downtime / night_hours,
                # )
                # combine previous expected downtime and random downtime
                down_starts = np.concatenate([down_starts, d_starts])
                down_ends = np.concatenate([down_ends, d_ends])

        if add_unscheduled_downtime:
            # Keep original unscheduled downtime (whole night's worth)
            unscheduled_downtime = UnscheduledDowntimeData(start_time=survey_start, survey_length=3700)
            # Count per-night.
            for ds, de in zip(unscheduled_downtime.downtime["start"], unscheduled_downtime.downtime["end"]):
                # Nights before count_start are removed later.
                if de > count_start and de < survey_end:
                    if de - ds >= TimeDelta(1, format="jd"):
                        # Ensure these downtime start/end are on dayobs,
                        # when the overall downtime was 1 night or more.
                        dsm = np.floor(ds.mjd) + 0.5
                        dem = np.floor(de.mjd) + 0.5
                        d_starts = np.arange(dsm, dem, 1)
                        d_ends = d_starts + 1
                    else:
                        d_starts = np.array([ds.mjd])
                        d_ends = np.array([de.mjd])
                    down_starts = np.concatenate([down_starts, d_starts])
                    down_ends = np.concatenate([down_ends, d_ends])

        # Now consolidate!
        # Sort and then remove overlaps
        sorted_order = np.argsort(down_starts)
        down_starts = down_starts[sorted_order]
        down_ends = down_ends[sorted_order]

        # Remove overlaps
        diff = down_starts[1:] - down_ends[0:-1]
        while np.min(diff) < 0:
            tts = down_starts[0:-1].copy()
            tte = down_ends[0:-1].copy()
            for i, (ds, de) in enumerate(zip(tts, tte)):
                if down_starts[i + 1] < de:
                    new_end = np.max([de, down_ends[i + 1]])
                    down_ends[i] = new_end
                    down_ends[i + 1] = new_end

            good = np.where(down_ends - np.roll(down_ends, 1) != 0)
            down_ends = down_ends[good]
            down_starts = down_starts[good]
            diff = down_starts[1:] - down_ends[0:-1]

    if add_downtime and real_downtime and visits is None:
        raise ValueError("No visits found and but real_downtime is True.")

    # Replace downtime before downtime_start, if real_downtime
    if add_downtime and real_downtime and visits is not None:

        # Identify gaps/downtime starts
        edges = np.where(np.diff(visits[obs_start_mjd_key].values) > 230 / 60 / 60 / 24)[0]
        # Every time there is a gap, a dropout "starts"
        dropout_starts = visits.iloc[edges]["obs_end_mjd"].values
        # And at the end of each gap, a dropout "ends"
        dropout_ends = visits.iloc[edges + 1][obs_start_mjd_key].values - 150 / 60 / 60 / 24

        if visits.obs_end_mjd.max() < downtime_start.mjd:
            # If the last visit ended before the downtime simulation should
            # start, it should trigger an additional dropout.
            dropout_starts = np.concatenate([dropout_starts, np.array([visits.obs_end_mjd.max()])])
            dropout_ends = np.concatenate([dropout_ends, np.array([downtime_start.mjd - 0.001])])

        d_starts = []
        d_ends = []
        for ds, de in zip(dropout_starts, dropout_ends):
            idx_s = np.where(ds >= dayobsmjd)[0][-1]
            idx_e = np.where(de >= dayobsmjd)[0][-1]
            if idx_s == idx_e:
                d_starts += [ds]
                d_ends += [de]
            else:
                idx_s = idx_s + 1
                if idx_e == idx_s:
                    d_starts += [ds]
                    d_starts += [dayobsmjd[idx_s]]
                    d_ends += [dayobsmjd[idx_e]]
                    d_ends += [de]
                else:
                    idx_e = idx_e + 1
                    d_starts += [ds]
                    d_starts += list(dayobsmjd[idx_s:idx_e])
                    d_ends += list(dayobsmjd[idx_s:idx_e])
                    d_ends += [de]

        # Use only real downtime until the last visit (or downtime_start,
        # if that is later), then continue with only sim downtime.
        # Simulated downtime crossing this time is cut to start there.
        sim_start = max(downtime_start.mjd, visits["obs_end_mjd"].max())
        keep = np.where(down_ends > sim_start)
        keep_starts = np.maximum(down_starts[keep], sim_start)
        keep_ends = down_ends[keep]

        down_starts = np.concatenate([d_starts, keep_starts])
        down_ends = np.concatenate([d_ends, keep_ends])

    # Trim all of these to sunrise/sunset
    # use sunsets/sunrises over the period 'downtime_obs_start'
    alm_start = np.where(abs(almanac.sunsets["sunset"] - count_start.mjd) < 0.5)[0][0]
    alm_end = np.where(abs(almanac.sunsets["sunset"] - survey_end.mjd) < 0.5)[0][0]
    evening_twi = almanac.sunsets[alm_start:alm_end]["sun_n12_setting"]
    morning_twi = almanac.sunsets[alm_start:alm_end]["sun_n12_rising"]
    actual_sunsets = almanac.sunsets[alm_start:alm_end]["sunset"]
    actual_sunrises = almanac.sunsets[alm_start:alm_end]["sunrise"]

    downtime_starts = []
    downtime_ends = []
    eps = 0.0001
    for ds, de in zip(down_starts, down_ends):
        # If this downtime started before the range of times we're checking,
        # or if it starts after the end of times: skip it.
        if (ds < count_start.mjd) or (ds > survey_end.mjd):
            continue
        idx = np.where(ds >= dayobsmjd)[0][-1]
        if ds < actual_sunsets[idx]:
            downtime_starts.append(actual_sunsets[idx])
        else:
            downtime_starts.append(ds)
        idx = np.where(de > dayobsmjd)[0][-1]
        # If we ended up on a day boundary, have to back up one night
        if np.abs(de - dayobsmjd[idx]) < eps:
            idx = idx - 1
        if de > actual_sunrises[idx]:
            downtime_ends.append(actual_sunrises[idx])
        else:
            downtime_ends.append(de)

    # Turn into an array of downtimes for sim_runner
    # down_starts/ down_ends should be mjd times for ModelObservatory
    downtimes = np.array(
        list(zip(downtime_starts, downtime_ends)),
        dtype=list(zip(["start", "end"], [float, float])),
    )
    downtimes.sort(order="start")

    # Eliminate overlaps (just in case)
    diff = downtimes["start"][1:] - downtimes["end"][0:-1]
    while np.min(diff) < 0:
        logging.info("found overlap in downtimes")
        for i, dt in enumerate(downtimes[0:-1]):
            if downtimes["start"][i + 1] < dt["end"]:
                new_end = np.max([dt["end"], downtimes["end"][i + 1]])
                downtimes[i]["end"] = new_end
                downtimes[i + 1]["end"] = new_end

        good = np.where(downtimes["end"] - np.roll(downtimes["end"], 1) != 0)
        downtimes = downtimes[good]
        diff = downtimes["start"][1:] - downtimes["end"][0:-1]

    # Count up downtime within each night
    downtime_per_night = np.zeros(len(evening_twi))
    for start, end in zip(downtimes["start"], downtimes["end"]):
        idx = np.where((start >= dayobsmjd) & (end <= dayobsmjd + 1))
        if len(idx[0]) == 0:
            logging.error(
                "no index identified"
                f" {start} {end} {Time(start, format='mjd').iso} {Time(end, format='mjd').iso}",
            )
            continue
        if len(idx[0]) > 1:
            logging.error(
                "more than one index identified"
                f" {start} {end} {Time(start, format='mjd').iso} {Time(end, format='mjd').iso}",
            )
            logging.error((idx, dayobsmjd[idx], evening_twi[idx], morning_twi[idx]))
        if start < evening_twi[idx]:
            dstart = evening_twi[idx]
        else:
            dstart = start
        if end > morning_twi[idx]:
            dend = morning_twi[idx]
        else:
            dend = end
        downtime_per_night[idx] += (dend - dstart) * 24

    survey_info["downtimes"] = downtimes
    survey_info["dayobsmjd"] = dayobsmjd
    survey_info["sunrises12"] = morning_twi
    survey_info["sunsets12"] = evening_twi
    hours_in_night = (morning_twi - evening_twi) * 24
    survey_info["hours_in_night"] = hours_in_night
    survey_info["downtime_per_night"] = downtime_per_night
    survey_info["avail_per_night"] = hours_in_night - downtime_per_night
    survey_info["system_availability"] = np.nanmean(
        survey_info["avail_per_night"] / survey_info["hours_in_night"]
    )
    LOGGER.info(f"Max length of night {hours_in_night.max()} min length of night {hours_in_night.min()}")
    LOGGER.info(
        f"Total nighttime {hours_in_night.sum()}, "
        f"total downtime {downtime_per_night.sum()}, "
        f"available time {hours_in_night.sum() - downtime_per_night.sum()}"
    )
    LOGGER.info(f"Average availability {survey_info['system_availability']}")

    return survey_info


def setup_observatory_summit(
    survey_info: dict,
    seeing: float | str | None = None,
    add_clouds: bool = False,
    cloud_offset_year: int = 0,
    cloud_db: str | None = None,
    too_server: SimTargetooServer | None = None,
    time_setup: Time | None = None,
    expected_wait_settle: float = EXPECTED_WAIT_SETTLE,
    close_loop_filter_time: float = 0,
    efd_client: InfluxQueryClient | None = None,
) -> ModelObservatory:
    """Configure a model observatory matching the velocity/acceleration/jerk
    parameters at `time_setup`.

    Parameters
    ----------
    survey_info
        The survey_info dictionary returned by `survey_times`.
        Note that the survey_info carries the downtime information,
        as well as the survey_start information.
    seeing
        If specified as a float, then the constant seeing model will be used.
        If specified as string, this will be used as the seeing database path.
        If None, the standard model seeing database will be used.
    add_clouds
        If True, use our standard cloud downtime model.
        If False, use the 'ideal' cloud model resulting in no downtime.
    cloud_offset_year
        If add_clouds is true, this will enable an offset from the
        default year.
        The 1997 El Nino year is an offset of 22.
    cloud_db
        If not None, this will be used as the cloud databse path.
        If None, the standard cloud model database will be used.
    too_server
        A `SimTargetooServer` wrapping a list of TargetoO
        (target of opportunity) events.
    time_setup
        The Time at which to consider the observatory TMA configuration.
        If None, uses CURRENT_TMA_DEFAULT settings.
    expected_wait_settle
        The current wait and/or settle time beyond TMA movement expected
        for the visit gap.
    close_loop_filter_time
        The extra time (in seconds) to add to a filter change to account
        for close-loop iterations.
        With 2 close-loop iterations this is currently about 210s.
    efd_client
        The (now-authenticated) InfluxQueryClient for the EFD database.

    Returns
    -------
    model_observatory
        ModelObservatory complete with seeing model, cloud (weather downtime)
        model, and also downtimes (due to engineering).
    """
    seeing_data = None
    seeing_db = None
    if seeing is not None:
        if isinstance(seeing, (float, int)):
            seeing_data = ConstantSeeingData()
            seeing_data.fwhm_500 = seeing
        else:
            seeing_db = seeing
    # Potentially a bigger system contribution
    seeing_model = SeeingModel()

    if add_clouds:
        cloud_data = None
    else:
        cloud_data = "ideal"

    # TODO
    # create lookup table for expected_wait_settle over time
    # create lookup table for close_loop_filter_time over time
    if expected_wait_settle is None:
        expected_wait_settle = 3.0
    if close_loop_filter_time is None:
        close_loop_filter_time = 0

    observatory = ModelObservatory(
        nside=survey_info["nside"],
        mjd=survey_info["survey_start"].mjd,
        mjd_start=survey_info["survey_start"].mjd,
        cloud_data=cloud_data,
        cloud_offset_year=cloud_offset_year,
        cloud_db=cloud_db,
        seeing_data=seeing_data,
        seeing_db=seeing_db,
        wind_data=None,
        downtimes=survey_info["downtimes"],
        sim_to_o=too_server,
    )
    observatory.seeing_model = seeing_model

    if time_setup is not None and efd_client is not None:
        try:
            tma = observatory_status.get_tma_limits(
                time_setup, time_setup + TimeDelta(1 / 24, format="jd"), efd_client
            )
            tma_performance = dict(tma.iloc[-1])
            tma_performance["settle_time"] = expected_wait_settle
            observatory.setup_telescope(**tma_performance)
            LOGGER.info(
                f"Setting up summit observatory with altitude_maxspeed {tma_performance['altitude_maxspeed']}"
            )
        except KeyError:
            LOGGER.info("EFD not accessible. Will fall back to CURRENT_TMA_DEFAULT.")
            time_setup = None
    # "summit-20 TMA" - but this is a label from the summit, not 20% in all
    else:
        tma = CURRENT_TMA_DEFAULT
        tma["settle_time"] = expected_wait_settle
        observatory.setup_telescope(**tma)
        LOGGER.info("Setting up summit observatory as CURRENT_TMA_DEFAULT")

    # Set up camera with band changetime
    observatory.setup_camera(band_changetime=120 + close_loop_filter_time, readtime=3.07)
    # Remove close-loop optics iterations
    observatory.observatory.setup_optics(cl_delay=[0.0, 0.0], cl_altlimit=[0.0, 9.0, 90.0])

    return observatory


def setup_observatory_simulation(
    survey_info: dict,
    seeing: float | str | None = None,
    add_clouds: bool = False,
    cloud_offset_year: int = 0,
    cloud_db: str | None = None,
    too_server: SimTargetooServer | None = None,
) -> ModelObservatory:
    """Configure a 20% TMA model observatory.
    This approximates average summit performance at present.

    Parameters
    ----------
    survey_info
        The survey_info dictionary returned by `survey_times`.
        Note that the survey_info carries the downtime information,
        as well as the survey_start information.
    seeing
        If specified as a float, then the constant seeing model will be used.
        If specified as string, this will be used as the seeing database path.
        If None, the standard model seeing database will be used.
    add_clouds
        If True, use our standard cloud downtime model.
        If False, use the 'ideal' cloud model resulting in no downtime.
    cloud_offset_year
        If add_clouds is true, this will enable an offset from the
        default year.
        The 1997 El Nino year is an offset of 22.
    cloud_db
        If not None, this will be used as the cloud databse path.
        If None, the standard cloud model database will be used.
    too_server
        A `SimTargetooServer` wrapping a list of TargetoO
        (target of opportunity) events.

    Returns
    -------
    model_observatory
        ModelObservatory complete with seeing model, cloud (weather downtime)
        model, and also downtimes (due to engineering).
    """
    seeing_data = None
    seeing_db = None
    if seeing is not None:
        if isinstance(seeing, (float, int)):
            seeing_data = ConstantSeeingData()
            seeing_data.fwhm_500 = seeing
        else:
            seeing_db = seeing
    # Potentially a bigger system contribution
    seeing_model = SeeingModel()

    if add_clouds:
        cloud_data = None
    else:
        cloud_data = "ideal"

    observatory = ModelObservatory(
        nside=survey_info["nside"],
        mjd=survey_info["survey_start"].mjd,
        mjd_start=survey_info["survey_start"].mjd,
        cloud_data=cloud_data,
        cloud_db=cloud_db,
        cloud_offset_year=cloud_offset_year,
        seeing_data=seeing_data,
        seeing_db=seeing_db,
        wind_data=None,
        downtimes=survey_info["downtimes"],
        sim_to_o=too_server,
    )
    observatory.seeing_model = seeing_model
    tma_performance = tma_movement(20)
    observatory.setup_telescope(**tma_performance)
    observatory.setup_camera(band_changetime=140, readtime=3.07)
    return observatory


class SlewScatter:
    """Callable to return some scatter for the slew, using
    the fits from `lsst_survey_sim.slew_scatter_fits.slew_scatter_model`.

    Parameters
    ----------
    min_visit_gap
        The minimum visit gap allowable. This should be at least the readtime.
    """

    def __init__(self, min_visit_gap: float = 3.07) -> None:
        self.min_visit_gap = min_visit_gap
        self.model = load_slew_scatter_model()
        self.prev_obs = ObservationArray(n=0)

    def __call__(self, obs: ObservationArray | None = None) -> float:
        """Return a randomized offset for the visit overhead.

        Parameters
        ----------
        obs
            The observation to be acquired.

        Returns
        -------
        offset : `float`
            Random offset (seconds).
        """
        df = pd.DataFrame(np.concatenate([self.prev_obs, obs]))
        # The slew model fit code uses different column names ..
        df = df.rename(
            {
                "slewtime": "slew_model",
                "slewdist": "slew_distance",
                "mjd": "obs_start_mjd",
                "dec": "s_dec",
                "alt": "altitude",
                "az": "azimuth",
                "rotSkyPos": "sky_rotation",
                "rotTelPos": "physical_rotator_angle",
            },
            axis=1,
        )
        day_obs = pd.Series(
            rn_dayobs.mjd_to_day_obs_array(df["obs_start_mjd"]), index=df.index, name="day_obs"
        )
        visit_id = pd.Series(np.arange(0, len(df)), index=df.index, name="visit_id")
        df = pd.merge(df, pd.DataFrame([day_obs, visit_id]).T, left_index=True, right_index=True)

        # There are some other options possible to set here,
        # but 'fitted' will use the fitted model where available and a mean
        # of the last configuration when not (which is generally what we want).
        # 'gap' indicates that it will return the gap, not the 'scatter' alone.
        # While not obvious, there is a slightly better match when using
        # gap and then subtracting off the model, so this is what I've done.
        model_scatter = self.model.sample(df, offset="fitted", what="gap")

        # Check that we haven't gone below our minimum:
        scattered_gap: float = np.maximum(model_scatter.values[-1], self.min_visit_gap)

        # Pull out just the scatter
        slew_scatter: float = scattered_gap - obs["slewtime"][0]

        # Save this observation for the next slew.
        self.prev_obs = obs

        return slew_scatter


class SlewScatterSimple:
    """Callable to return some scatter for the slew.

    Attempts to match the general scale of the scatter observed
    from the summit as of late Jan 2026.

    Parameters
    ----------
    seed
        Random number seed.
    slew_scale
        The scale for the scatter in the slew offsets (seconds).
        The offset here is implemented as the absolute value of a
        normal distribution with mean 0 and stdev = slew_scale.
        **This meaning is different than that of the ``slew_scale``
        parameter used in
        `rubin_sim.sim_archive.prenight.AnomalousOverheadFunc`,
        in which ``slew_scale`` *scales* the input slew time,
        rather than applying an offest to it.**
        ``slew_scale`` in *this* class maps more closely to the ``scale``
        key of the ``scatter_kwargs`` of ``AnomalousOverheadFunc``.
    """

    def __init__(self, seed: int = 42, slew_scale: None | float = 1.75) -> None:
        if slew_scale is None:
            slew_scale = OVERHEAD_SCATTER_SCALE

        self.rng = np.random.default_rng(seed)
        self.slew_scale = slew_scale

    def __call__(self, obs: ObservationArray | None = None) -> float:
        """Return a randomized offset for the visit overhead.

        Parameters
        ----------
        obs
            The observation to be acquired.

        Returns
        -------
        offset : `float`
            Random offset (seconds).
        """

        slew_scatter: float = np.abs(self.rng.normal(0, self.slew_scale))

        return slew_scatter


def save_opsim(
    observatory: ModelObservatory,
    observations: ObservationArray,
    initial_opsim: pd.DataFrame | None,
    filename: str | None = None,
) -> pd.DataFrame:
    """Combine the initial (opsim formatted) visits with the observation array
    returned from the scheduler simulation.  Optionally saves the result
    to a standard opsim sqlite database.

    Parameters
    ----------
    observatory
        Model Observatory from the simulation.
        Used to save the metadata about the model observatory and site models
        to the sqlite file.
    observations
        The ObservationsArray created by the scheduler in the simulation.
    initial_opsim
        The initial opsim visits fed into the scheduler to start the
        simulation.
        Often (especially for SV) these are likely to be visits converted
        from the ConsDB. Note that extra columns are fine! We can keep
        extra consdb information available if desired (this can be useful
        for double-checking).
    filename
        If provided, this is the filename into which to save the
        (complete) opsim results. Recommend naming this something like
        `sv_{day_obs}.db` where dayobs is the integer dayobs on which the
        new sv simulation was

    Returns
    -------
    visits_df
        A DataFrame of both initial and simulated visits, in opsim format.
    """
    if len(observations) > 0:
        sim_visits = SchemaConverter().obs2opsim(observations)
        if initial_opsim is not None:
            visits_df = pd.concat([initial_opsim, sim_visits])
        else:
            visits_df = sim_visits
    else:
        visits_df = initial_opsim
    if filename is not None:
        con = sqlite3.connect(filename)
        visits_df.to_sql("observations", con, index=False, if_exists="replace")
        info = run_info_table(observatory)
        df_info = pd.DataFrame(info)
        df_info.to_sql("info", con, if_exists="replace")
        con.close()
    return visits_df
