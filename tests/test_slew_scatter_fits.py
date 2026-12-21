import unittest

import numpy as np
import pandas as pd

from lsst_survey_sim.slew_scatter_fits import MOVE_TYPES, load_slew_scatter_model


class TestSlewScatterFits(unittest.TestCase):

    def test_sample_scatter(self) -> None:
        model = load_slew_scatter_model()
        n = 1000
        rot_config = next(iter(model.rotator))
        for move_type in MOVE_TYPES:
            r = model.sample_scatter(
                slew_model=np.full(n, 6.0),
                move_type=move_type,
                filter_pair="r->i",
                rot_config=rot_config,
                seed=42,
                d_az=np.full(n, 60.0),
            )
            self.assertEqual(r.shape, (n,))
            self.assertTrue(np.all(np.isfinite(r)))
            lower = model.dome_min_residual if move_type == "dome" else model.min_residual
            self.assertTrue(np.all(r >= lower))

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
            )
        )
        gaps = model.sample(visits, offset="mean", seed=1)
        self.assertEqual(len(gaps), n)
        self.assertTrue(gaps.index.equals(visits.index))
        floor = model.offset_distribution(model.night_config.get(20261214))[0]
        self.assertTrue(np.all(gaps >= visits.slew_model + floor + model.min_residual))


if __name__ == "__main__":
    unittest.main()
