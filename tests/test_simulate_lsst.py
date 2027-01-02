import os
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lsst_survey_sim import simulate_lsst


@contextmanager
def temp_cwd() -> Iterator:
    with TemporaryDirectory() as temp_dir:
        old_cwd = os.getcwd()
        try:
            os.chdir(temp_dir)
            yield
        finally:
            os.chdir(old_cwd)


class TestSimulateLsst(unittest.TestCase):
    def setUp(self) -> None:
        with temp_cwd():
            # setup also tests pulling the git repo
            # Get git repo for scheduler directory
            config_dir = "ts_config_scheduler"
            simulate_lsst.get_config_repo(
                ts_config_scheduler_commit="develop",
                clone_path=config_dir,
            )
            self.assertTrue(os.path.isdir(config_dir))


class TestGetEndpoints(unittest.TestCase):
    def test_cached_by_site(self) -> None:
        with (
            patch.dict(simulate_lsst._ENDPOINTS_CACHE, clear=True),
            patch.object(
                simulate_lsst.connections,
                "get_clients",
                side_effect=lambda tokenfile, site: {"tokenfile": tokenfile, "site": site},
            ) as get_clients,
        ):
            first = simulate_lsst.get_endpoints(tokenfile="a", site="usdf")
            # The tokenfile does not matter once the site is cached
            self.assertIs(simulate_lsst.get_endpoints(tokenfile="b", site="usdf"), first)
            self.assertIs(simulate_lsst.get_endpoints(site="usdf"), first)
            self.assertEqual(get_clients.call_count, 1)
            # Another site has its own endpoints
            self.assertEqual(simulate_lsst.get_endpoints(tokenfile="a", site="summit")["site"], "summit")
            self.assertIs(simulate_lsst.get_endpoints(tokenfile="a", site="usdf"), first)
            self.assertEqual(get_clients.call_count, 2)
            # And a refresh uses the new tokenfile
            refreshed = simulate_lsst.get_endpoints(tokenfile="b", site="usdf", force_refresh=True)
            self.assertEqual(refreshed["tokenfile"], "b")


if __name__ == "__main__":
    unittest.main()
