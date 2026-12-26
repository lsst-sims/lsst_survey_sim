"""Model of the scatter between the slew model and the observed visit gaps.

Per visit: slew model time s, observed visit gap g, night (day_obs) n.

1. Visits are ordered by (night, obs_start_mjd). The previous visit is
   used only if the visit_id counter is consecutive.
2. d = g - s. Visits outside lower_cut <= d <= upper_cut (-10, +30 s)
   are outside the model, and so are nights before min_day_obs
   (20260601).
3. Night floor: `estimate_floor` of d over kept, non-dome visits with
   s <= slew_max_for_offset (30 s). Nights with fewer than
   min_night_points usable visits get floor 0 and are left out of the
   fit; a night with more visits that all fail the cuts raises.
   Nights whose floor is more than max_floor_excess (3 s) above the
   median floor of their configuration are left out of the fit
   automatically (scheduler not running at speed).
4. Residual r = d - floor. Peaks are truncated at -1 s
   (min_residual), or -6 s for dome moves (dome_min_residual).
5. Move types:
   "filter"   band differs from the previous visit's band
   "dome"     absolute change in azimuth > 30 deg (dome-limited)
   "rotator"  slew_distance < 0.5 deg and absolute change in
              physical_rotator_angle > 1 deg (rotator-limited)
   "ordinary" everything else
6. Scatter models (truncated ExGauss mixtures):
   ordinary : weights depend on the slew model time; fit separately for
              each night configuration (pooled fit as fallback)
   rotator  : weights depend on the declination (s_dec) of the pointing
   dome     : weights depend on the absolute change in azimuth
   filter   : per filter-pair shift (shrunk to the overall median)
              plus one shared shape

Each night has a configuration label, used to group night floors and to
select the ordinary-move fit (from 20261207 the floor is ~1 s lower and
ordinary moves have more ~+5 s delays). It comes from the ``config``
argument (label, dict night -> label, or callable), a ``config`` column,
or the default rule ``day_obs >= 20261207 -> "from_20261207"`` else
``"before_20261207"``.
"""

__all__ = ["MOVE_TYPES", "SlewResidualModel"]

import json
import logging
from collections.abc import Callable, Hashable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .peak_mixture import PeakMixture, estimate_floor, fit_best_k

if TYPE_CHECKING:
    from matplotlib.figure import Figure

LOGGER = logging.getLogger(__name__)

MOVE_TYPES = ("ordinary", "rotator", "dome", "filter")
REQUIRED_COLUMNS = (
    "visit_id",
    "obs_start_mjd",
    "slew_model",
    "slew_distance",
    "band",
    "azimuth",
    "physical_rotator_angle",
    "s_dec",
)
SCHEMA_VERSION = 7

FloatArray = npt.NDArray[np.float64]
NightConfig = str | Mapping[Hashable, str] | Callable[[Hashable], str] | None


class SlewResidualModel:
    """Per-night floor plus move-type dependent scatter between the slew
    model and the observed visit gaps.

    Parameters
    ----------
    n_peaks
        Number of peaks per move type ("ordinary", "rotator", "dome",
        "filter"); None chooses by BIC. Default: 3 for ordinary.
    ordinary_weight_degree
        Polynomial degree (in log slew time) of the ordinary weights.
    ordinary_width_trend
        Let ordinary peak widths vary with slew time.
    lower_cut, upper_cut
        Visits with visit_gap - slew_model outside this range are
        outside the model (seconds).
    min_night_points
        Minimum usable visits for a night floor.
    slew_max_for_offset
        Only slews up to this time (seconds) set the night floor.
    min_residual
        Truncation of the scatter below the floor (seconds).
    floor_kw
        Keyword arguments for `estimate_floor`.
    rot_slew_max, rot_min_move
        Rotator-only moves: slew_distance below rot_slew_max (deg) and
        rotator move above rot_min_move (deg).
    pair_shrink
        Pseudo-count shrinking filter-pair shifts to the overall median.
    dome_az_min
        Azimuth change (deg) above which a move is a dome move.
    dome_min_residual
        Truncation of the scatter for dome moves (seconds).
    dome_weight_degree
        Polynomial degree (in log azimuth change) of the dome weights.
    ordinary_by_config
        Fit ordinary moves separately for each night configuration with at
        least ``min_ordinary_config_visits`` ordinary moves.
    min_ordinary_config_visits
        Minimum ordinary moves for a configuration's own ordinary fit.
    rotator_weight_degree
        Polynomial degree (in declination) of the rotator-only weights.
    config_threshold
        Default rule: nights >= this are "from_<threshold>", else
        "before_<threshold>".
    max_floor_excess
        Nights whose floor is more than this (seconds) above their
        configuration's median floor are left out of the fit.
    min_day_obs
        Nights before this are left out of the fit and of `add_nights`
        (default 20260601: May 2026 behaves differently, see the docs).
        None keeps all nights.
    night_col
        Column holding the night label (day_obs).
    """

    _CONFIG = (
        "n_peaks",
        "ordinary_weight_degree",
        "ordinary_width_trend",
        "lower_cut",
        "upper_cut",
        "min_night_points",
        "slew_max_for_offset",
        "min_residual",
        "floor_kw",
        "rot_slew_max",
        "rot_min_move",
        "pair_shrink",
        "dome_az_min",
        "dome_min_residual",
        "dome_weight_degree",
        "rotator_weight_degree",
        "config_threshold",
        "ordinary_by_config",
        "min_ordinary_config_visits",
        "max_floor_excess",
        "night_col",
        "min_day_obs",
    )

    def __init__(
        self,
        n_peaks: dict[str, int | None] | None = None,
        ordinary_weight_degree: int = 1,
        ordinary_width_trend: bool = False,
        lower_cut: float = -10.0,
        upper_cut: float = 30.0,
        min_night_points: int = 10,
        slew_max_for_offset: float = 30.0,
        min_residual: float = -1.0,
        floor_kw: dict[str, Any] | None = None,
        rot_slew_max: float = 0.5,
        rot_min_move: float = 1.0,
        pair_shrink: float = 10.0,
        dome_az_min: float = 30.0,
        dome_min_residual: float = -6.0,
        dome_weight_degree: int = 1,
        rotator_weight_degree: int = 1,
        config_threshold: int = 20261207,
        max_floor_excess: float = 3.0,
        night_col: str = "day_obs",
        min_day_obs: int | None = 20260601,
        ordinary_by_config: bool = True,
        min_ordinary_config_visits: int = 1000,
    ) -> None:
        self.n_peaks: dict[str, int | None] = {
            "ordinary": 3,
            "rotator": None,
            "dome": None,
            "filter": None,
            **(n_peaks or {}),
        }
        self.ordinary_weight_degree = ordinary_weight_degree
        self.ordinary_width_trend = ordinary_width_trend
        self.lower_cut = lower_cut
        self.upper_cut = upper_cut
        self.min_night_points = min_night_points
        self.slew_max_for_offset = slew_max_for_offset
        self.min_residual = float(min_residual)
        self.floor_kw: dict[str, Any] = {"stat": 0.1, **(floor_kw or {})}
        self.rot_slew_max = rot_slew_max
        self.rot_min_move = rot_min_move
        self.pair_shrink = pair_shrink
        self.dome_az_min = dome_az_min
        self.dome_min_residual = float(dome_min_residual)
        self.dome_weight_degree = dome_weight_degree
        self.rotator_weight_degree = rotator_weight_degree
        self.config_threshold = config_threshold
        self.max_floor_excess = max_floor_excess
        self.night_col = night_col
        self.min_day_obs = min_day_obs
        self.ordinary_by_config = ordinary_by_config
        self.min_ordinary_config_visits = min_ordinary_config_visits

        # Fitted state.
        self.floors: dict[Hashable, float] = {}
        self.night_config: dict[Hashable, str] = {}
        self.excluded_nights: list[Hashable] = []
        self.auto_excluded_nights: list[Hashable] = []
        self.user_excluded_nights: list[Hashable] = []
        self.config_floor_median: dict[str, float] = {}
        self.counts: dict[str, Any] = {}
        self.ordinary = PeakMixture()
        self.ordinary_config: dict[str, PeakMixture] = {}
        self.rotator = PeakMixture()
        self.dome = PeakMixture()
        self.filter = PeakMixture()
        self.filter_shift: dict[str, float] = {}
        self.filter_global_shift = 0.0
        self.filter_pair_counts: dict[str, int] = {}
        self._data: pd.DataFrame | None = None

    # ---------------- classification ---------------- #
    @staticmethod
    def _night_labels(nights: pd.Series) -> pd.Series:
        """Night labels as integers when they are all integer-valued, so
        that e.g. "20261214", 20261214.0 and 20261214 all match the fitted
        nights. Other labels are returned unchanged.
        """
        numeric = pd.to_numeric(nights, errors="coerce")
        if len(numeric) > 0 and bool(numeric.notna().all()) and bool((numeric % 1 == 0).all()):
            return numeric.astype(np.int64)
        return nights

    def _drop_early_nights(self, c: pd.DataFrame) -> pd.DataFrame:
        """Remove nights before ``min_day_obs`` (numeric labels only)."""
        if self.min_day_obs is None or not pd.api.types.is_numeric_dtype(c["night"]):
            return c
        early = c["night"] < self.min_day_obs
        if early.any():
            LOGGER.info(
                "Leaving out %d nights before %s (%d visits)",
                c.loc[early, "night"].nunique(),
                self.min_day_obs,
                int(early.sum()),
            )
        return c.loc[~early]

    def _config(
        self, nights: npt.ArrayLike, config: NightConfig, column: pd.Series | None
    ) -> npt.NDArray[np.str_]:
        nights_arr = np.asarray(nights)
        if config is None:
            if column is not None:
                return np.asarray(column.astype(str).to_numpy(), dtype=str)
            t = self.config_threshold
            return np.where(nights_arr >= t, f"from_{t}", f"before_{t}")
        if isinstance(config, str):
            return np.full(len(nights_arr), config)
        if isinstance(config, Mapping):
            cfg_map = {self._night_labels(pd.Series([k])).iloc[0]: v for k, v in config.items()}
            return np.array([str(cfg_map[n]) for n in nights_arr])
        if callable(config):
            return np.array([str(config(n)) for n in nights_arr])
        raise ValueError("config must be None, a label, a mapping or a function")

    def classify(self, df: pd.DataFrame, config: NightConfig = None) -> pd.DataFrame:
        """Sorted copy of ``df`` (original index kept) with the move type
        and helper columns.

        Parameters
        ----------
        df
            Visits, with the columns in ``REQUIRED_COLUMNS``, the night
            column and (for fitting) visit_gap.
        config
            Night configuration label(s); see the module docstring.

        Returns
        -------
        classified : `pd.DataFrame`
        """
        missing = [c for c in (*REQUIRED_COLUMNS, self.night_col) if c not in df.columns]
        if missing:
            raise KeyError(f"missing columns: {missing}")
        if self.night_col != "night":
            df = df.drop(columns=["night"], errors="ignore").rename(columns={self.night_col: "night"})
        df = df.assign(night=self._night_labels(df["night"]))
        c = df.sort_values(["night", "obs_start_mjd"]).copy()
        prev = c.groupby("night", sort=False).shift(1)
        c["consecutive"] = (c.visit_id - prev.visit_id == 1) & prev.visit_id.notna()
        c["d"] = c.visit_gap - c.slew_model
        c["keep"] = (c.d >= self.lower_cut) & (c.d <= self.upper_cut)
        c["filter_change"] = c.consecutive & (c.band != prev.band)
        c["filter_pair"] = np.where(c.filter_change, prev.band.astype(str) + "->" + c.band.astype(str), "")
        c["d_rot_phys"] = np.where(
            c.consecutive, c.physical_rotator_angle - prev.physical_rotator_angle, np.nan
        )
        c["d_az"] = np.where(c.consecutive, np.abs((c.azimuth - prev.azimuth + 180) % 360 - 180), np.nan)
        dome = ~c.filter_change & (c.d_az > self.dome_az_min)
        rot = (
            ~c.filter_change
            & ~dome
            & (c.slew_distance < self.rot_slew_max)
            & (np.abs(c.d_rot_phys) > self.rot_min_move)
        )
        c["move_type"] = np.where(
            c.filter_change, "filter", np.where(dome, "dome", np.where(rot, "rotator", "ordinary"))
        )
        # Small slews with unknown rotator motion cannot be classified.
        c["classifiable"] = c.consecutive & ~((c.slew_distance < self.rot_slew_max) & c.d_rot_phys.isna())
        col = c["config"] if "config" in c.columns else None
        c["night_config"] = self._config(c.night.to_numpy(), config, col)
        return c

    # ---------------- night floors ---------------- #
    def _night_floors(
        self, c: pd.DataFrame
    ) -> tuple[dict[Hashable, float], dict[Hashable, str], list[Hashable]]:
        floors: dict[Hashable, float] = {}
        configs: dict[Hashable, str] = {}
        too_small: list[Hashable] = []
        for n, sub in c.groupby("night"):
            if not sub.keep.any() and len(sub) > self.min_night_points:
                raise ValueError(
                    f"night {n!r}: all {len(sub)} visits fail the cuts "
                    f"({self.lower_cut} <= gap - slew <= {self.upper_cut})"
                )
            dd = sub.d[sub.keep & (sub.slew_model <= self.slew_max_for_offset) & (sub.move_type != "dome")]
            if len(dd) < self.min_night_points:
                too_small.append(n)
                floors[n] = 0.0
            else:
                floors[n] = estimate_floor(dd.to_numpy(), **self.floor_kw)
            configs[n] = str(sub.night_config.mode().iloc[0])
        return floors, configs, too_small

    def _reference_floor(self, cfg: str) -> float:
        """Median floor of a configuration (overall median if unknown)."""
        return self.config_floor_median.get(str(cfg), self.config_floor_median["__all__"])

    def _high_floor(self, n: Hashable) -> bool:
        excess = self.floors[n] - self._reference_floor(self.night_config[n])
        return bool(excess > self.max_floor_excess)

    # ---------------- fit ---------------- #
    def fit(
        self,
        df: pd.DataFrame,
        config: NightConfig = None,
        exclude_nights: Iterable[Hashable] = (),
        n_restarts: int = 6,
        seed: int = 0,
    ) -> "SlewResidualModel":
        """Fit to all visits in ``df``.

        To add new data, concatenate it with the old data and fit again
        (duplicate visit_ids are dropped). Nights with an excessive
        floor are excluded automatically; ``exclude_nights`` adds more.

        Parameters
        ----------
        df
            Visits (see `classify`), including visit_gap.
        config
            Night configuration label(s); see the module docstring.
        exclude_nights
            Further nights to leave out of the fit.
        n_restarts
            Random restarts per peak fit.
        seed
            Random seed.

        Returns
        -------
        self : `SlewResidualModel`
        """
        df = df.drop_duplicates("visit_id", keep="last")
        # Classify before dropping early nights, so the first visit after
        # min_day_obs keeps its previous visit.
        c = self._drop_early_nights(self.classify(df, config))

        # Night floors, and exclusion of nights with excessive floors.
        self.floors, self.night_config, too_small = self._night_floors(c)
        self.excluded_nights = too_small
        ok = [n for n in self.floors if n not in too_small]
        v = pd.Series({n: self.floors[n] for n in ok}, dtype=float)
        cfg = pd.Series({n: str(self.night_config[n]) for n in ok}, dtype=str)
        self.config_floor_median = {str(k): float(v[cfg == k].median()) for k in cfg.unique()}
        self.config_floor_median["__all__"] = float(v.median())
        self.auto_excluded_nights = [n for n in ok if self._high_floor(n)]
        excl = list(exclude_nights)
        self.user_excluded_nights = list(self._night_labels(pd.Series(excl))) if excl else []
        drop = set(too_small) | set(self.auto_excluded_nights) | set(self.user_excluded_nights)
        if self.auto_excluded_nights:
            LOGGER.info(
                "Nights excluded automatically (floor > %gs above their config median): %s",
                self.max_floor_excess,
                ", ".join(f"{n} ({self.floors[n]:.2f}s)" for n in self.auto_excluded_nights),
            )
        c["floor"] = c.night.map(self.floors)
        c["r"] = c.d - c.floor
        c["lower"] = np.where(c.move_type == "dome", self.dome_min_residual, self.min_residual)
        c["used"] = c.keep & c.classifiable & ~c.night.isin(list(drop)) & (c.r >= c.lower)
        u = c[c.used]
        self.counts = dict(
            total=int(len(c)),
            pass_cuts=int(c.keep.sum()),
            below_floor=int((c.keep & (c.r < c.lower)).sum()),
            used=int(len(u)),
            by_type={str(k): int(val) for k, val in u.move_type.value_counts().items()},
            nights_by_config={
                str(k): int(val) for k, val in u.groupby("night_config").night.nunique().items()
            },
        )

        # Ordinary moves: weights depend on the slew model time.
        o = u[u.move_type == "ordinary"]
        LOGGER.info("Fitting ordinary moves (%d visits)", len(o))
        k_ord = self.n_peaks["ordinary"] or 3
        self.ordinary = PeakMixture(k_ord, self.ordinary_weight_degree, self.ordinary_width_trend).fit(
            o.r.to_numpy(), o.slew_model.to_numpy(), self.min_residual, n_restarts, seed
        )
        # And separately for each night configuration with enough visits.
        self.ordinary_config = {}
        if self.ordinary_by_config:
            for ocfg, sub in o.groupby("night_config"):
                if len(sub) < self.min_ordinary_config_visits:
                    LOGGER.info(
                        "Ordinary moves, config %r: only %d visits; using the pooled fit", ocfg, len(sub)
                    )
                    continue
                LOGGER.info("Fitting ordinary moves, config %r (%d visits)", ocfg, len(sub))
                self.ordinary_config[str(ocfg)] = PeakMixture(
                    k_ord, self.ordinary_weight_degree, self.ordinary_width_trend
                ).fit(sub.r.to_numpy(), sub.slew_model.to_numpy(), self.min_residual, n_restarts, seed)

        # Rotator-only moves: weights depend on the declination.
        ro = u[u.move_type == "rotator"]
        LOGGER.info("Fitting rotator-only moves (%d visits)", len(ro))
        k = self.n_peaks["rotator"]
        deg = self.rotator_weight_degree
        self.rotator = (
            PeakMixture(k, deg if k > 1 else 0, False, "linear").fit(
                ro.r.to_numpy(), ro.s_dec.to_numpy(), self.min_residual, n_restarts, seed
            )
            if k
            else fit_best_k(
                ro.r.to_numpy(),
                ro.s_dec.to_numpy(),
                self.min_residual,
                (1, 2, 3, 4),
                weight_degree=deg,
                s_transform="linear",
                n_restarts=n_restarts,
                seed=seed,
            )
        )

        # Dome-limited moves: weights depend on the azimuth change.
        dm = u[u.move_type == "dome"]
        LOGGER.info("Fitting dome moves (%d visits)", len(dm))
        k = self.n_peaks["dome"]
        self.dome = (
            PeakMixture(k, self.dome_weight_degree if k > 1 else 0).fit(
                dm.r.to_numpy(), dm.d_az.to_numpy(), self.dome_min_residual, n_restarts, seed
            )
            if k
            else fit_best_k(
                dm.r.to_numpy(),
                dm.d_az.to_numpy(),
                self.dome_min_residual,
                (1, 2, 3),
                weight_degree=self.dome_weight_degree,
                n_restarts=n_restarts,
                seed=seed,
            )
        )

        # Filter changes: shrunk per-pair shift plus a shared shape.
        f = u[u.move_type == "filter"]
        LOGGER.info("Fitting filter changes (%d visits)", len(f))
        gmed = float(f.r.median())
        g = f.groupby("filter_pair").r.agg(["median", "size"])
        self.filter_global_shift = gmed
        self.filter_shift = {
            str(p): float(
                (row["size"] * row["median"] + self.pair_shrink * gmed) / (row["size"] + self.pair_shrink)
            )
            for p, row in g.iterrows()
        }
        self.filter_pair_counts = {str(p): int(val) for p, val in g["size"].items()}
        shift = f.filter_pair.map(self.filter_shift).to_numpy().astype(float)
        e = f.r.to_numpy() - shift
        lower = self.min_residual - shift
        k = self.n_peaks["filter"]
        self.filter = (
            PeakMixture(k).fit(e, None, lower, n_restarts, seed)
            if k
            else fit_best_k(e, None, lower, (1, 2, 3), n_restarts=n_restarts, seed=seed)
        )

        self._data = c
        return self

    # ---------------- offsets ---------------- #
    def _fitted_floor_nights(self) -> list[Hashable]:
        bad = set(self.excluded_nights) | set(self.user_excluded_nights) | set(self.auto_excluded_nights)
        return [n for n in self.floors if n not in bad]

    def offset_distribution(self, config: str | None = None) -> tuple[float, float]:
        """(mean, std) of the floors of nights used in the fit,
        optionally only for nights with configuration ``config``.
        """
        ns = self._fitted_floor_nights()
        if config is not None:
            ns_cfg = [n for n in ns if str(self.night_config[n]) == str(config)]
            ns = ns_cfg or ns
        v = np.array([self.floors[n] for n in ns])
        return float(v.mean()), float(v.std())

    def add_nights(self, df: pd.DataFrame, config: NightConfig = None, replace: bool = False) -> pd.DataFrame:
        """Add floors for new nights without refitting the peaks.

        Uses the same floor rule and high-floor exclusion as `fit`,
        against the configuration medians from the last fit. Nights
        already in the model are skipped unless ``replace``.

        Parameters
        ----------
        df
            Visits for the new nights, including visit_gap.
        config
            Night configuration label(s); see the module docstring.
        replace
            Recompute floors of nights already in the model.

        Returns
        -------
        added : `pd.DataFrame`
            One row per added night: floor, configuration, reference
            floor and status.
        """
        c = self._drop_early_nights(self.classify(df.drop_duplicates("visit_id", keep="last"), config))
        if not replace:
            c = c[~c.night.isin(list(self.floors))]
        floors, configs, too_small = self._night_floors(c)
        rows = []
        for n in floors:
            self.floors[n], self.night_config[n] = floors[n], configs[n]
            for lst in (self.excluded_nights, self.auto_excluded_nights):
                if n in lst:
                    lst.remove(n)
            if n in too_small:
                self.excluded_nights.append(n)
                status = "too few visits (floor 0)"
            elif self._high_floor(n):
                self.auto_excluded_nights.append(n)
                status = "excluded: high floor"
            else:
                status = "ok"
            if str(configs[n]) not in self.config_floor_median:
                status += f"; new config {configs[n]!r} (reference floor: all nights)"
            rows.append(
                dict(
                    night=n,
                    floor=floors[n],
                    config=configs[n],
                    reference_floor=self._reference_floor(configs[n]),
                    status=status,
                )
            )
        return pd.DataFrame(rows)

    # ---------------- scatter for given visits ---------------- #
    def _filter_shift(self, pairs: npt.ArrayLike) -> FloatArray:
        return np.array([self.filter_shift.get(str(p), self.filter_global_shift) for p in np.asarray(pairs)])

    def _ordinary_fit(self, cfg: object) -> PeakMixture:
        """Ordinary-move fit for a configuration (pooled fit if none)."""
        return self.ordinary_config.get(str(cfg), self.ordinary)

    def sample_scatter(
        self,
        slew_model: npt.ArrayLike,
        move_type: npt.ArrayLike,
        filter_pair: npt.ArrayLike | None = None,
        dec: npt.ArrayLike | None = None,
        seed: np.random.Generator | int | None = None,
        d_az: npt.ArrayLike | None = None,
        config: npt.ArrayLike | None = None,
    ) -> FloatArray:
        """Draw scatter r = visit_gap - slew_model - night floor.

        Parameters
        ----------
        slew_model
            Slew model times (seconds).
        move_type
            One of ``MOVE_TYPES`` per visit (or a single value).
        filter_pair
            "prev->new" band pair, for filter changes.
        dec
            Declination of the pointing (s_dec, deg), for rotator-only
            moves.
        seed
            Random seed or generator.
        d_az
            Absolute change in azimuth (deg), for dome moves.
        config
            Night configuration label, selecting the ordinary-move fit;
            unknown or missing labels use the pooled ordinary fit.

        Returns
        -------
        r : `np.ndarray`
            Scatter (seconds), never below the truncation of its move
            type (-1 s, or -6 s for dome moves).
        """
        rng = np.random.default_rng(seed)
        s = np.atleast_1d(np.asarray(slew_model, dtype=float))
        n = len(s)
        mt = np.broadcast_to(np.asarray(move_type), (n,))
        fp = np.broadcast_to(np.asarray(filter_pair if filter_pair is not None else ""), (n,))
        dc = np.broadcast_to(np.asarray(dec if dec is not None else np.nan, dtype=float), (n,))
        az = np.broadcast_to(np.asarray(d_az if d_az is not None else np.nan, dtype=float), (n,))
        unknown = set(np.unique(mt)) - set(MOVE_TYPES)
        if unknown:
            raise ValueError(f"unknown move types: {sorted(unknown)}")
        r = np.empty(n)
        cf = np.broadcast_to(np.asarray(config if config is not None else ""), (n,))
        for cfg in np.unique(cf[mt == "ordinary"]):
            m = (mt == "ordinary") & (cf == cfg)
            r[m] = self._ordinary_fit(cfg).sample(int(m.sum()), s[m], self.min_residual, rng)
        m = mt == "rotator"
        if m.any():
            if self.rotator.uses_s and np.isnan(dc[m]).any():
                raise ValueError("rotator-only moves need dec")
            r[m] = self.rotator.sample(int(m.sum()), dc[m], self.min_residual, rng)
        m = mt == "dome"
        if m.any():
            if np.isnan(az[m]).any():
                raise ValueError("dome moves need d_az")
            r[m] = self.dome.sample(int(m.sum()), az[m], self.dome_min_residual, rng)
        m = mt == "filter"
        if m.any():
            sh = self._filter_shift(fp[m])
            r[m] = sh + self.filter.sample(int(m.sum()), None, self.min_residual - sh, rng)
        return r

    def logpdf(
        self,
        r: npt.ArrayLike,
        slew_model: npt.ArrayLike,
        move_type: npt.ArrayLike,
        filter_pair: npt.ArrayLike | None = None,
        dec: npt.ArrayLike | None = None,
        d_az: npt.ArrayLike | None = None,
        config: npt.ArrayLike | None = None,
    ) -> FloatArray:
        """Log density of scatter ``r`` (arguments as `sample_scatter`)."""
        rv = np.atleast_1d(np.asarray(r, dtype=float))
        n = len(rv)
        s = np.broadcast_to(np.asarray(slew_model, dtype=float), (n,))
        mt = np.broadcast_to(np.asarray(move_type), (n,))
        fp = np.broadcast_to(np.asarray(filter_pair if filter_pair is not None else ""), (n,))
        dc = np.broadcast_to(np.asarray(dec if dec is not None else np.nan, dtype=float), (n,))
        az = np.broadcast_to(np.asarray(d_az if d_az is not None else np.nan, dtype=float), (n,))
        out = np.full(n, -np.inf)
        cf = np.broadcast_to(np.asarray(config if config is not None else ""), (n,))
        for cfg in np.unique(cf[mt == "ordinary"]):
            m = (mt == "ordinary") & (cf == cfg)
            out[m] = self._ordinary_fit(cfg).logpdf(rv[m], s[m], self.min_residual)
        m = mt == "rotator"
        if m.any():
            out[m] = self.rotator.logpdf(rv[m], dc[m], self.min_residual)
        m = mt == "dome"
        if m.any():
            out[m] = self.dome.logpdf(rv[m], az[m], self.dome_min_residual)
        m = mt == "filter"
        if m.any():
            sh = self._filter_shift(fp[m])
            out[m] = self.filter.logpdf(rv[m] - sh, None, self.min_residual - sh)
        return out

    def sample(
        self,
        df: pd.DataFrame,
        offset: str | float = "fitted",
        config: NightConfig = None,
        what: str = "gap",
        seed: np.random.Generator | int | None = None,
    ) -> pd.Series:
        """Simulate visit gaps (or scatter) for the visits in ``df``.

        Parameters
        ----------
        df
            Visits (see `classify`); visit_gap is not needed.
        offset
            Night floor to use: "fitted" (each night's own floor; the
            configuration mean, with an info log message, for nights
            without one), "mean"
            (configuration mean), "draw" (one floor per night drawn from
            the configuration's spread) or a number.
        config
            Night configuration label(s); see the module docstring.
        what
            "gap" (slew_model + floor + scatter) or "scatter".
            "gap" reproduces the actual visit gap values better.
        seed
            Random seed or generator.

        Returns
        -------
        simulated : `pd.Series`
            Aligned with ``df.index``.
        """
        rng = np.random.default_rng(seed)
        d = df.copy()
        if "visit_gap" not in d:
            d["visit_gap"] = d.slew_model
        c = self.classify(d, config)
        r = self.sample_scatter(
            c.slew_model.to_numpy(),
            c.move_type.to_numpy(),
            c.filter_pair.to_numpy(),
            c.s_dec.to_numpy(),
            rng,
            d_az=c.d_az.to_numpy(),
            config=c.night_config.to_numpy(),
        )
        if what == "scatter":
            return pd.Series(r, index=c.index).reindex(df.index)
        if what != "gap":
            raise ValueError("what must be 'gap' or 'scatter'")
        floor = np.empty(len(c))
        fallback: list[str] = []
        for n, idx in c.groupby("night").indices.items():
            cfg = str(c.night_config.to_numpy()[idx[0]])
            mean, std = self.offset_distribution(cfg)
            if isinstance(offset, (int, float)):
                floor[idx] = offset
            elif offset == "fitted":
                has_floor = n in self.floors and n not in self.excluded_nights
                floor[idx] = self.floors[n] if has_floor else mean
                if not has_floor:
                    fallback.append(f"{n} ({cfg}: {mean:.2f}s)")
            elif offset == "mean":
                floor[idx] = mean
            elif offset == "draw":
                floor[idx] = rng.normal(mean, std)
            else:
                raise ValueError("offset must be 'fitted', 'mean', 'draw' or a number")
        if fallback:
            LOGGER.debug(
                "No fitted floor for nights %s; using the mean floor of fitted nights "
                "with the same configuration.",
                ", ".join(fallback),
            )
        gap = c.slew_model.to_numpy() + floor + r
        return pd.Series(gap, index=c.index).reindex(df.index)

    # ---------------- reporting ---------------- #
    def summary(self) -> str:
        """Print and return a text summary of the fitted model."""
        ct = self.counts
        lines = [
            f"visits: {ct['total']} total, {ct['pass_cuts']} pass cuts, "
            f"{ct['below_floor']} below the truncation, {ct['used']} used",
            f"  used by move type: {ct['by_type']} | nights by config: {ct['nights_by_config']}",
            f"nights excluded (too few visits, floor 0): {self.excluded_nights}",
            "  high floor (auto): "
            + str({n: round(self.floors[n], 2) for n in self.auto_excluded_nights})
            + f" | by request: {self.user_excluded_nights}",
            "median floor by config: " + str({k: round(v, 3) for k, v in self.config_floor_median.items()}),
        ]
        for cfg in sorted({str(v) for v in self.night_config.values()}):
            mean, std = self.offset_distribution(cfg)
            lines.append(f"night floor, config {cfg}: mean {mean:.3f}  std {std:.3f}")
        sq = np.array([4.0, 6.0, 10.0, 30.0, 100.0])
        for name, o in [("pooled", self.ordinary), *self.ordinary_config.items()]:
            lines.append(
                f"ORDINARY, {name} ({o.K} peaks, n={o.n_obs}): peak locations {np.round(o.peak_locations, 2)}"
            )
            for sv, w, sg, ta in zip(sq, o.weights_at(sq), *o.widths_at(sq)):
                lines.append(
                    f"  slew {sv:5.0f}s: weights {np.round(w, 3)} "
                    f"sigma {np.round(sg, 2)} tau {np.round(ta, 2)}"
                )
        rt = self.rotator
        lines.append(
            f"ROTATOR-ONLY ({rt.K} peaks, n={rt.n_obs}): peak locations {np.round(rt.peak_locations, 2)}"
        )
        dq = np.array([-60.0, -45.0, -30.0, -15.0, 0.0, 5.0])
        for dv, w, sg, ta in zip(dq, rt.weights_at(dq), *rt.widths_at(dq)):
            lines.append(
                f"  dec {dv:5.0f}: weights {np.round(w, 3)} sigma {np.round(sg, 2)} tau {np.round(ta, 2)}"
            )
        dm = self.dome
        lines.append(
            f"DOME MOVES (|d az| > {self.dome_az_min:g} deg; {dm.K} peaks, n={dm.n_obs}): "
            f"peak locations {np.round(dm.peak_locations, 2)}"
        )
        aq = np.array([35.0, 60.0, 100.0, 150.0])
        for av, w, sg, ta in zip(aq, dm.weights_at(aq), *dm.widths_at(aq)):
            lines.append(
                f"  |d az| {av:5.0f}: weights {np.round(w, 3)} sigma {np.round(sg, 2)} tau {np.round(ta, 2)}"
            )
        lines.append(
            f"FILTER CHANGES (shape: {self.filter.K} peaks, n={self.filter.n_obs}): {self.filter.describe()}"
        )
        lines.append(
            f"  overall median shift {self.filter_global_shift:.2f}s; per pair (shrunk, n): "
            + ", ".join(
                f"{p} {val:.1f} ({self.filter_pair_counts[p]})"
                for p, val in sorted(self.filter_shift.items(), key=lambda kv: kv[1])
            )
        )
        text = "\n".join(lines)
        print(text)
        return text

    def plot(self, seed: int = 0) -> "Figure":
        """Observed vs simulated scatter for each move type (needs the
        data from `fit`).
        """
        import matplotlib.pyplot as plt

        if self._data is None:
            raise RuntimeError("plot() needs a model fitted in this session")
        u = self._data[self._data.used]
        ordn = u[u.move_type == "ordinary"]
        groups = [
            (f"ordinary, {cfg}", ordn[ordn.night_config == cfg]) for cfg in sorted(ordn.night_config.unique())
        ]
        rot = u[u.move_type == "rotator"]
        groups += [
            ("rotator, dec <= -15", rot[rot.s_dec <= -15]),
            ("rotator, dec > -15", rot[rot.s_dec > -15]),
        ]
        groups += [(f"dome (|d az| > {self.dome_az_min:g})", u[u.move_type == "dome"])]
        groups += [("filter change", u[u.move_type == "filter"])]
        fig, axes = plt.subplots(1, len(groups), figsize=(4.5 * len(groups), 3.6))
        bins = np.arange(-7, 30, 0.2)
        for ax, (name, g) in zip(np.atleast_1d(axes), groups):
            sim = self.sample_scatter(
                np.repeat(g.slew_model.to_numpy(), 5),
                np.repeat(g.move_type.to_numpy(), 5),
                np.repeat(g.filter_pair.to_numpy(), 5),
                np.repeat(g.s_dec.to_numpy(), 5),
                seed,
                d_az=np.repeat(g.d_az.to_numpy(), 5),
                config=np.repeat(g.night_config.to_numpy(), 5),
            )
            ax.hist(g.r, bins=bins, density=True, color="0.8", label=f"observed (n={len(g)})")
            ax.hist(sim, bins=bins, density=True, histtype="step", color="C3", lw=1.4, label="model")
            ax.set_title(name)
            ax.set_xlabel("gap - slew - night floor [s]")
            ax.set_yscale("log")
            ax.legend(fontsize=8)
            if name.startswith(("rotator", "ordinary", "dome")):
                ax.set_xlim(-7 if name.startswith("dome") else -1.5, 16)
        fig.tight_layout()
        return fig

    # ---------------- save / load ---------------- #
    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation of the fitted model."""
        return dict(
            version=SCHEMA_VERSION,
            config={k: getattr(self, k) for k in self._CONFIG},
            floors={str(k): float(v) for k, v in self.floors.items()},
            night_config={str(k): str(v) for k, v in self.night_config.items()},
            excluded_nights=[str(n) for n in self.excluded_nights],
            auto_excluded_nights=[str(n) for n in self.auto_excluded_nights],
            user_excluded_nights=[str(n) for n in self.user_excluded_nights],
            config_floor_median=self.config_floor_median,
            ordinary=self.ordinary.to_dict(),
            ordinary_config={k: v.to_dict() for k, v in self.ordinary_config.items()},
            rotator=self.rotator.to_dict(),
            dome=self.dome.to_dict(),
            filter=self.filter.to_dict(),
            filter_shift=self.filter_shift,
            filter_global_shift=self.filter_global_shift,
            filter_pair_counts=self.filter_pair_counts,
            counts=self.counts,
        )

    def save(self, path: str | Path) -> None:
        """Save the fitted model to a JSON file."""
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SlewResidualModel":
        """Rebuild a fitted model from `to_dict` output."""
        if d.get("version", 0) < SCHEMA_VERSION:
            raise ValueError(f"model file version {d.get('version')} is older than {SCHEMA_VERSION}; refit")
        m = cls(**d["config"])

        def key(k: str) -> Hashable:
            # Restore numeric night labels where possible.
            try:
                v = float(k)
            except ValueError:
                return k
            return int(v) if v.is_integer() else v

        m.floors = {key(k): v for k, v in d["floors"].items()}
        m.night_config = {key(k): v for k, v in d["night_config"].items()}
        m.excluded_nights = [key(k) for k in d["excluded_nights"]]
        m.auto_excluded_nights = [key(k) for k in d["auto_excluded_nights"]]
        m.user_excluded_nights = [key(k) for k in d["user_excluded_nights"]]
        m.config_floor_median = d["config_floor_median"]
        m.ordinary = PeakMixture.from_dict(d["ordinary"])
        m.ordinary_config = {k: PeakMixture.from_dict(v) for k, v in d["ordinary_config"].items()}
        m.rotator = PeakMixture.from_dict(d["rotator"])
        m.dome = PeakMixture.from_dict(d["dome"])
        m.filter = PeakMixture.from_dict(d["filter"])
        m.filter_shift = d["filter_shift"]
        m.filter_global_shift = d["filter_global_shift"]
        m.filter_pair_counts = d["filter_pair_counts"]
        m.counts = d["counts"]
        return m

    @classmethod
    def load(cls, path: str | Path) -> "SlewResidualModel":
        """Load a model saved with `save`. Loaded models can sample,
        evaluate and summarize; `plot` needs a model fitted in this
        session.
        """
        with open(path) as fh:
            return cls.from_dict(json.load(fh))
