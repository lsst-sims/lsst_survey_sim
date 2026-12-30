import unittest

import numpy as np
import pandas as pd

from lsst_survey_sim.slew_scatter_fits import MOVE_TYPES, SlewResidualModel, load_slew_scatter_model


class TestSlewScatterFits(unittest.TestCase):

    def test_sample_scatter(self) -> None:
        model = load_slew_scatter_model()
        n = 1000
        for move_type in MOVE_TYPES:
            r = model.sample_scatter(
                slew_model=np.full(n, 6.0),
                move_type=move_type,
                filter_pair="r->i",
                dec=-30.0,
                seed=42,
                d_az=np.full(n, 60.0),
            )
            self.assertEqual(r.shape, (n,))
            self.assertTrue(np.all(np.isfinite(r)))
            lower = model.dome_min_residual if move_type == "dome" else model.min_residual
            self.assertTrue(np.all(r >= lower))

    @staticmethod
    def _night(day_obs: int | str, n: int = 20) -> pd.DataFrame:
        return pd.DataFrame(
            dict(
                visit_id=np.arange(n) + 1,
                day_obs=day_obs,
                obs_start_mjd=61388.0 + np.arange(n) * 4e-4,
                slew_model=np.full(n, 6.0),
                slew_distance=np.full(n, 3.0),
                band="r",
                azimuth=180.0 + 3.0 * np.arange(n),
                physical_rotator_angle=np.zeros(n),
                s_dec=np.full(n, -30.0),
            )
        )

    def test_day_obs_types(self) -> None:
        # String or float day_obs should match the fitted (integer) nights.
        model = load_slew_scatter_model()
        expected = model.sample(self._night(20261214), offset="fitted", seed=3)
        for day_obs in ("20261214", 20261214.0):
            gaps = model.sample(self._night(day_obs), offset="fitted", seed=3)  # type: ignore[arg-type]
            np.testing.assert_allclose(gaps, expected)

    def test_unknown_night_uses_mean(self) -> None:
        model = load_slew_scatter_model()
        visits = self._night(20370101)
        with self.assertLogs("lsst_survey_sim.slew_scatter_fits", level="DEBUG") as logs:
            gaps = model.sample(visits, offset="fitted", seed=4)
        self.assertTrue(any("No fitted floor for nights 20370101" in m for m in logs.output))
        mean_gaps = model.sample(visits, offset="mean", seed=4)
        np.testing.assert_allclose(gaps, mean_gaps)

    def test_min_day_obs(self) -> None:
        model = SlewResidualModel(min_day_obs=20260601)
        visits = pd.concat([self._night(20260520), self._night(20260715)], ignore_index=True)
        visits["visit_id"] = np.arange(len(visits)) + 1
        visits["visit_gap"] = visits.slew_model + 1.0
        kept = model._drop_early_nights(model.classify(visits))
        self.assertEqual(set(kept.night.unique()), {20260715})
        self.assertEqual(
            len(SlewResidualModel(min_day_obs=None)._drop_early_nights(model.classify(visits))), 40
        )

    def test_rotator_depends_on_dec(self) -> None:
        # Rotator-only delays are longer for near-equatorial pointings.
        model = load_slew_scatter_model()
        n = 4000
        south = model.sample_scatter(np.full(n, 4.0), "rotator", dec=-50.0, seed=5)
        equator = model.sample_scatter(np.full(n, 4.0), "rotator", dec=2.0, seed=5)
        self.assertLess(np.median(south), 3.0)
        self.assertGreater(np.median(equator), 4.0)

    def test_ordinary_by_config(self) -> None:
        # From 20261207 ordinary moves have more ~+5 s delays.
        model = load_slew_scatter_model()
        n = 20000
        slew = np.full(n, 6.0)
        frac = {}
        for cfg in ("before_20261207", "from_20261207"):
            r = model.sample_scatter(slew, "ordinary", seed=6, config=cfg)
            frac[cfg] = np.mean((r > 4.0) & (r < 6.5))
        self.assertGreater(frac["from_20261207"], 1.5 * frac["before_20261207"])
        # Unknown labels fall back to the pooled ordinary fit.
        r = model.sample_scatter(slew[:10], "ordinary", seed=6, config="unknown")
        self.assertEqual(r.shape, (10,))

    def test_sample_gaps(self) -> None:
        model = load_slew_scatter_model()
        n = 20
        visits = pd.DataFrame(
            dict(
                visit_id=np.arange(n) + 2026121400001,
                day_obs=20261214,
                obs_start_mjd=61388.0 + np.arange(n) * 4e-4,
                slew_model=np.full(n, 6.0),
                slew_distance=np.full(n, 3.0),
                band="r",
                azimuth=180.0 + 3.0 * np.arange(n),
                physical_rotator_angle=np.zeros(n),
                s_dec=np.full(n, -30.0),
            )
        )
        gaps = model.sample(visits, offset="mean", seed=1)
        self.assertEqual(len(gaps), n)
        self.assertTrue(gaps.index.equals(visits.index))
        floor = model.offset_distribution(model.night_config.get(20261214))[0]
        self.assertTrue(np.all(gaps >= visits.slew_model + floor + model.min_residual))


if __name__ == "__main__":
    unittest.main()
