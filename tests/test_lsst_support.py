import os
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rubin_nights.dayobs_utils as rn_dayobs
from astropy.time import Time, TimeDelta
from rubin_scheduler.site_models import UnscheduledDowntimeData
from rubin_scheduler.utils import SURVEY_START_MJD

from lsst_survey_sim import lsst_support


class TestLsstSupport(unittest.TestCase):

    def test_set_sim_flags(self) -> None:
        expected_sim_flags = [
            "day_obs",
            "next_day_obs",
            "end_day_obs",
            "downtime_start_day_obs",
            "today_day_obs",
            "add_downtime",
            "real_downtime",
            "add_clouds",
            "add_sim_toos",
        ]
        # We need to dynamically set "today"
        day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.today_day_obs())
        today = day_obs
        sim_nights = 1
        sim_flags = lsst_support.set_sim_flags(day_obs, sim_nights=sim_nights)
        for flag in expected_sim_flags:
            self.assertTrue(flag in sim_flags)
        # In this case - doing a simulation for today, one night only
        self.assertEqual(sim_flags["day_obs"], today)
        self.assertEqual(sim_flags["today_day_obs"], today)
        end_day_obs_time = rn_dayobs.day_obs_to_time(day_obs) + TimeDelta(sim_nights, format="jd")
        end_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(end_day_obs_time))
        self.assertEqual(sim_flags["end_day_obs"], end_day_obs)
        self.assertEqual(sim_flags["downtime_start_day_obs"], today)
        self.assertEqual(sim_flags["add_downtime"], False)
        self.assertEqual(sim_flags["real_downtime"], False)
        self.assertEqual(sim_flags["add_clouds"], False)
        self.assertEqual(sim_flags["add_sim_toos"], False)
        # For a day in the past - should by default try to use real downtime
        day_obs = rn_dayobs.day_obs_to_time(rn_dayobs.today_day_obs()) - TimeDelta(2, format="jd")
        day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(day_obs))
        sim_nights = 1
        sim_flags = lsst_support.set_sim_flags(day_obs, sim_nights=sim_nights)
        self.assertEqual(sim_flags["day_obs"], day_obs)
        self.assertEqual(sim_flags["today_day_obs"], today)
        end_day_obs_time = rn_dayobs.day_obs_to_time(day_obs) + TimeDelta(sim_nights, format="jd")
        end_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(end_day_obs_time))
        self.assertEqual(sim_flags["end_day_obs"], end_day_obs)
        # Simulated downtime starts today, when real data is likely to end
        self.assertEqual(sim_flags["downtime_start_day_obs"], today)
        self.assertEqual(sim_flags["add_downtime"], True)
        self.assertEqual(sim_flags["real_downtime"], True)
        self.assertEqual(sim_flags["add_clouds"], False)
        # For a day in the past with sim running beyond today
        sim_nights = 5
        sim_flags = lsst_support.set_sim_flags(day_obs, sim_nights=sim_nights)
        self.assertEqual(sim_flags["day_obs"], day_obs)
        self.assertEqual(sim_flags["today_day_obs"], today)
        end_day_obs_time = rn_dayobs.day_obs_to_time(day_obs) + TimeDelta(sim_nights, format="jd")
        end_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(end_day_obs_time))
        self.assertEqual(sim_flags["end_day_obs"], end_day_obs)
        self.assertEqual(sim_flags["downtime_start_day_obs"], today)
        self.assertEqual(sim_flags["add_downtime"], True)
        self.assertEqual(sim_flags["real_downtime"], True)
        self.assertEqual(sim_flags["add_clouds"], False)
        # For many days now or in the future
        day_obs = rn_dayobs.day_obs_to_time(rn_dayobs.today_day_obs()) + TimeDelta(2, format="jd")
        day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(day_obs))
        sim_nights = 30
        sim_flags = lsst_support.set_sim_flags(day_obs, sim_nights=sim_nights)
        self.assertEqual(sim_flags["day_obs"], day_obs)
        self.assertEqual(sim_flags["today_day_obs"], today)
        end_day_obs_time = rn_dayobs.day_obs_to_time(day_obs) + TimeDelta(sim_nights, format="jd")
        end_day_obs = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(end_day_obs_time))
        self.assertEqual(sim_flags["end_day_obs"], end_day_obs)
        self.assertEqual(sim_flags["downtime_start_day_obs"], day_obs)
        self.assertEqual(sim_flags["add_downtime"], True)
        self.assertEqual(sim_flags["add_clouds"], True)
        self.assertEqual(sim_flags["add_sim_toos"], True)

    def test_survey_footprint(self) -> None:
        footprint_arrays = lsst_support.survey_footprint(nside=32)
        # simply check that the footprint, labels and wfd_footprint are present
        for key in ["footprint", "labels", "wfd_fp"]:
            self.assertTrue(key in footprint_arrays)

        footprint_bands = footprint_arrays["footprint"].dtype.names
        if footprint_bands is None:
            self.fail()
        for band in ["u", "g", "r", "i", "z", "y"]:
            self.assertTrue(band in footprint_bands)

    def test_load_downtime(self) -> None:
        for name in ("planned_downtime", "other_downtime"):
            with self.subTest(name=name), TemporaryDirectory() as temp_dir:
                # The files in the package
                downtime = lsst_support._load_downtime(None, name)
                self.assertTrue((downtime["end_mjd"] > downtime["start_mjd"]).all())
                # Periods start at noon UTC
                self.assertTrue((downtime["start_mjd"] % 1 == 0.5).all())

                filename = os.path.join(temp_dir, "downtime.yaml")

                def load(text: str) -> pd.DataFrame:
                    with open(filename, "w") as f:
                        f.write(text)
                    return lsst_support._load_downtime(filename, name)

                downtime = load(f"{name}:\n  - start: 20270610\n    end: 20270701\n")
                self.assertEqual(len(downtime), 1)
                self.assertEqual(downtime["start_mjd"][0], Time("2027-06-10T12:00:00", scale="utc").mjd)
                self.assertEqual(downtime["end_mjd"][0], Time("2027-07-01T12:00:00", scale="utc").mjd)
                # No downtime at all is allowed
                self.assertEqual(len(load(f"{name}:\n")), 0)
                for bad in (
                    "wrong_name: 1\n",
                    f"{name}:\n  - start: 20270610\n",
                    f"{name}:\n  - start: 20271310\n    end: 20280101\n",
                    f"{name}:\n  - start: 20270701\n    end: 20270610\n",
                ):
                    with self.assertRaises(ValueError):
                        load(bad)

    def test_survey_downtimes(self) -> None:
        # Check without downtime
        today = rn_dayobs.day_obs_str_to_int(rn_dayobs.today_day_obs())
        survey_info = lsst_support.survey_times(downtime_start_day_obs=today, add_downtime=False)
        self.assertEqual(survey_info["downtime_per_night"].sum(), 0)
        # Check with downtime
        survey_info = lsst_support.survey_times(downtime_start_day_obs=today, add_downtime=True)
        self.assertTrue(survey_info["downtime_per_night"].sum() > 0)

    def test_downtime_types(self) -> None:
        # Each type of downtime can be included or left out separately.
        types = ["planned", "other", "engineering", "unscheduled", "fault"]

        def downtime(included: list[str]) -> np.ndarray:
            with TemporaryDirectory() as temp_dir:
                files = {}
                for name, start, end in (("planned", 20270610, 20270701), ("other", 20270712, 20270714)):
                    files[name] = os.path.join(temp_dir, f"{name}.yaml")
                    with open(files[name], "w") as f:
                        f.write(f"{name}_downtime:\n  - start: {start}\n    end: {end}\n")
                survey_info = lsst_support.survey_times(
                    downtime_start_day_obs=20270102,
                    planned_downtime_file=files["planned"],
                    other_downtime_file=files["other"],
                    add_planned_downtime="planned" in included,
                    add_other_downtime="other" in included,
                    add_engineering_downtime="engineering" in included,
                    add_unscheduled_downtime="unscheduled" in included,
                    add_fault_downtime="fault" in included,
                )
            return survey_info["downtime_per_night"]

        everything = downtime(types)
        np.testing.assert_array_equal(downtime([]), 0)
        each = [downtime([t]) for t in types]
        for t, one in zip(types, each):
            with self.subTest(downtime_type=t):
                self.assertTrue(one.sum() > 0)
                self.assertTrue(downtime([x for x in types if x != t]).sum() < everything.sum())
        # Faults block at least 2 minutes of every night.
        self.assertTrue((each[types.index("fault")][:365] >= 2 / 60 - 1e-6).all())
        # No type adds downtime which is not there with all of them,
        # and together they account for all of it.
        self.assertTrue((np.max(each, axis=0) <= everything + 1e-6).all())
        self.assertTrue((np.sum(each, axis=0) >= everything - 1e-6).all())

    def test_engineering_dates(self) -> None:
        # The part-nights of engineering run between fixed dates,
        # whatever the start of the downtime, and are followed by
        # a whole night every 25 nights.
        for start, first, last, first_whole in (
            (20260301, 20260630, 20270226, 20270302),
            (20270102, 20270105, 20270226, 20270302),
            (20270301, None, None, 20270302),
            # Whole nights are counted from 20270302, not from the start
            (20270401, None, None, 20270421),
        ):
            with self.subTest(start=start):
                survey_info = lsst_support.survey_times(
                    downtime_start_day_obs=start,
                    add_planned_downtime=False,
                    add_other_downtime=False,
                    add_unscheduled_downtime=False,
                    add_fault_downtime=False,
                )
                down = survey_info["downtime_per_night"] > 0
                whole_night = down & (survey_info["avail_per_night"] < 0.01)
                dayobsmjd = survey_info["dayobsmjd"][: len(down)]
                whole_nights = dayobsmjd[whole_night]
                self.assertEqual(whole_nights[0], rn_dayobs.day_obs_to_time(first_whole).mjd)
                np.testing.assert_array_equal(np.diff(whole_nights), 25)
                nights = dayobsmjd[down & ~whole_night]
                if first is None:
                    self.assertEqual(len(nights), 0)
                else:
                    self.assertEqual(nights.min(), rn_dayobs.day_obs_to_time(first).mjd)
                    self.assertEqual(nights.max(), rn_dayobs.day_obs_to_time(last).mjd)

    def test_real_downtime(self) -> None:
        # Real downtime should be used up to the last visit, or
        # downtime_start_day_obs if later, then only simulated downtime.
        start_mjd = rn_dayobs.day_obs_to_time(20270602).mjd

        def check(last_end: float, simulated: bool) -> None:
            # Visits between 0.55 and 0.75 days after noon UTC on each of
            # the previous three nights, and maybe also on the first night
            hours = [np.arange(start_mjd - n + 0.55, start_mjd - n + 0.75, 0.0005) for n in (3, 2, 1)]
            if last_end > 0:
                hours.append(np.arange(start_mjd + 0.55, start_mjd + last_end, 0.0005))
            obs_start = np.concatenate(hours)
            visits = pd.DataFrame({"obs_start_mjd": obs_start, "obs_end_mjd": obs_start + 30 / 86400})
            survey_info = lsst_support.survey_times(
                downtime_start_day_obs=20270602,
                real_downtime=True,
                visits=visits,
                add_planned_downtime=simulated,
                add_other_downtime=simulated,
                add_engineering_downtime=simulated,
                add_unscheduled_downtime=simulated,
                add_fault_downtime=simulated,
            )
            available = survey_info["avail_per_night"]
            dayobsmjd = survey_info["dayobsmjd"][: len(available)]
            last_real = np.where(dayobsmjd == start_mjd - 1)[0][0]
            # The night before the start only has the time used by visits
            self.assertTrue(abs(available[last_real] - 0.2 * 24) < 0.2)
            downtimes = survey_info["downtimes"]
            if last_end > 0:
                # Nothing blocks the visits on the first night
                overlap = (downtimes["start"] < obs_start[-1]) & (downtimes["end"] > start_mjd + 0.551)
                self.assertEqual(overlap.sum(), 0)
            if not simulated:
                # And all of the time after the last visit is available
                expected = survey_info["sunrises12"][last_real + 1] - max(
                    survey_info["sunsets12"][last_real + 1], visits["obs_start_mjd"].max() if last_end else 0
                )
                if last_end > 0:
                    expected += last_end - 0.55
                self.assertTrue(abs(available[last_real + 1] - expected * 24) < 0.1)

        for last_end in (0, 0.7):
            for simulated in (True, False):
                with self.subTest(last_end=last_end, simulated=simulated):
                    check(last_end, simulated)

    def test_repeatable_downtimes(self) -> None:
        # A night has the same downtime for any start or length.
        def downtime(start: int, ndays: float) -> tuple[np.ndarray, np.ndarray]:
            survey_info = lsst_support.survey_times(
                downtime_start_day_obs=start, new_downtime_ndays=ndays, survey_start_mjd=SURVEY_START_MJD
            )
            downtime_per_night = survey_info["downtime_per_night"]
            return survey_info["dayobsmjd"][: len(downtime_per_night)], downtime_per_night

        # Compare a year, from each start
        mjds, expected = downtime(20260629, 2000)
        unscheduled = UnscheduledDowntimeData(
            start_time=Time(SURVEY_START_MJD, format="mjd"), survey_length=3700
        ).downtime
        # Include a start in the middle of a long unscheduled downtime
        long = next(
            s
            for s, e in zip(unscheduled["start"], unscheduled["end"])
            if s.mjd > mjds[0] + 200 and (e - s).jd >= 3
        )
        mid_outage = rn_dayobs.day_obs_str_to_int(rn_dayobs.time_to_day_obs(Time(long.mjd + 1, format="mjd")))
        for start, ndays in ((20270102, 2000), (20270109, 2000), (20270109, 1000), (mid_outage, 2000)):
            with self.subTest(start=start, ndays=ndays):
                mjd_start = rn_dayobs.day_obs_to_time(start).mjd
                compare_mjds, values = downtime(start, ndays)
                in_year = (mjds >= mjd_start) & (mjds < mjd_start + 365)
                in_year_compare = (compare_mjds >= mjd_start) & (compare_mjds < mjd_start + 365)
                np.testing.assert_allclose(values[in_year_compare], expected[in_year], atol=1e-6)

    def test_whole_night_downtimes(self) -> None:
        # Every night of a whole-night downtime should be blocked,
        # including the last one and downtimes of a single night.
        with TemporaryDirectory() as temp_dir:
            planned_file = os.path.join(temp_dir, "planned.yaml")
            with open(planned_file, "w") as f:
                f.write("planned_downtime:\n  - start: 20270610\n    end: 20270701\n")
            other_file = os.path.join(temp_dir, "other.yaml")
            with open(other_file, "w") as f:
                f.write("other_downtime:\n  - start: 20270712\n    end: 20270713\n")
            survey_info = lsst_support.survey_times(
                downtime_start_day_obs=20270102,
                planned_downtime_file=planned_file,
                other_downtime_file=other_file,
            )
        # dayobsmjd can have one more night than the almanac values
        available = survey_info["avail_per_night"]
        dayobsmjd = survey_info["dayobsmjd"][: len(available)]

        def check_blocked(start: float, end: float) -> None:
            nights = (dayobsmjd >= start) & (dayobsmjd < end)
            self.assertEqual(nights.sum(), end - start)
            np.testing.assert_allclose(available[nights], 0, atol=1e-6)

        known = [(20270610, 20270701), (20270712, 20270713)]
        for start, end in known:
            check_blocked(rn_dayobs.day_obs_to_time(start).mjd, rn_dayobs.day_obs_to_time(end).mjd)
        # The night after the shutdown is available
        first_night_back = np.where(dayobsmjd == rn_dayobs.day_obs_to_time(20270701).mjd)[0][0]
        self.assertTrue(available[first_night_back] > 0)

        # And the random whole-night downtimes
        unscheduled = UnscheduledDowntimeData(
            start_time=survey_info["survey_start"], survey_length=3700
        ).downtime
        n_checked = 0
        for start, end in zip(unscheduled["start"], unscheduled["end"]):
            if start > survey_info["downtime_start"]:
                check_blocked(np.floor(start.mjd) + 0.5, np.floor(end.mjd) + 0.5)
                n_checked += 1
        self.assertTrue(n_checked > 0)


if __name__ == "__main__":
    unittest.main()
