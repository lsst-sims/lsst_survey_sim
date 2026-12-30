"""Prepare visit data, fit the slew scatter model, and load fitted models.

Command line::

    fit_slew_scatter visit_slew_info.parquet slew_scatter_model.json
"""

__all__ = [
    "DEFAULT_MODEL_FILE",
    "prepare_visits",
    "fit_slew_scatter",
    "load_slew_scatter_model",
    "fit_slew_scatter_cli",
]

import argparse
import logging
from importlib import resources
from pathlib import Path

import pandas as pd

from .slew_scatter_model import REQUIRED_COLUMNS, SlewResidualModel

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_FILE = "slew_scatter_model.json"


def prepare_visits(visits: str | Path | pd.DataFrame, night_col: str = "day_obs") -> pd.DataFrame:
    """Read and clean visit data for fitting.

    Parameters
    ----------
    visits
        Path to a parquet file, or a DataFrame, with one row per visit
        and columns visit_id, ``night_col``, obs_start_mjd, visit_gap,
        slew_model, slew_distance, band, azimuth and
        physical_rotator_angle.
    night_col
        Column holding the night label.

    Returns
    -------
    visits : `pd.DataFrame`
        Visits with duplicate visit_ids dropped, rows missing
        visit_gap, slew_model or obs_start_mjd removed, sorted by night
        and start time.
    """
    df = pd.read_parquet(visits) if isinstance(visits, (str, Path)) else visits.copy()
    needed = (*REQUIRED_COLUMNS, "visit_gap", night_col)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"visit data is missing columns: {missing}")
    n_in = len(df)
    df = df.drop_duplicates("visit_id", keep="last")
    df = df.dropna(subset=["visit_gap", "slew_model", "obs_start_mjd"])
    df = df.sort_values([night_col, "obs_start_mjd"]).reset_index(drop=True)
    LOGGER.info("Prepared %d of %d visits", len(df), n_in)
    return df


def fit_slew_scatter(
    visits: str | Path | pd.DataFrame,
    output: str | Path | None = None,
    **model_kwargs: object,
) -> SlewResidualModel:
    """Prepare visits, fit a `SlewResidualModel` and optionally save it.

    Parameters
    ----------
    visits
        Parquet file or DataFrame (see `prepare_visits`).
    output
        If given, the fitted model is saved to this JSON file.
    **model_kwargs
        Passed to `SlewResidualModel`.

    Returns
    -------
    model : `SlewResidualModel`
    """
    model = SlewResidualModel(**model_kwargs)  # type: ignore[arg-type]
    df = prepare_visits(visits, night_col=model.night_col)
    model.fit(df)
    if output is not None:
        model.save(output)
        LOGGER.info("Saved fitted model to %s", output)
    return model


def load_slew_scatter_model(path: str | Path | None = None) -> SlewResidualModel:
    """Load a fitted slew scatter model.

    Parameters
    ----------
    path
        JSON file written by `SlewResidualModel.save`. Default: the
        model packaged with lsst_survey_sim.

    Returns
    -------
    model : `SlewResidualModel`
    """
    if path is not None:
        return SlewResidualModel.load(path)
    packaged = resources.files("lsst_survey_sim.slew_scatter_fits").joinpath("data", DEFAULT_MODEL_FILE)
    with resources.as_file(packaged) as fn:
        return SlewResidualModel.load(fn)


def fit_slew_scatter_cli(cli_args: list = []) -> int:
    parser = argparse.ArgumentParser(description="Fit the slew scatter model to visit data")
    parser.add_argument("visits", type=str, help="Parquet file of visits.")
    parser.add_argument("output", type=str, help="JSON file to write the fitted model to.")
    parser.add_argument("--night-col", type=str, default="day_obs", help="Column with the night label.")
    parser.add_argument(
        "--min-day-obs", type=int, default=20260601, help="Leave out nights before this day_obs."
    )
    args = parser.parse_args() if len(cli_args) == 0 else parser.parse_args(cli_args)
    logging.basicConfig(level=logging.INFO)
    model = fit_slew_scatter(args.visits, args.output, night_col=args.night_col, min_day_obs=args.min_day_obs)
    model.summary()
    return 0
