"""Truncated exponentially-modified Gaussian mixtures used to describe
the scatter between the slew model and the observed visit gaps.
"""

__all__ = [
    "exgauss_logpdf",
    "exgauss_logsf",
    "estimate_floor",
    "PeakMixture",
    "fit_best_k",
]

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import optimize
from scipy.special import log_ndtr, logsumexp

FloatArray = npt.NDArray[np.float64]
ArrayLike = npt.ArrayLike


def exgauss_logpdf(x: ArrayLike, mu: ArrayLike, sigma: ArrayLike, tau: ArrayLike) -> FloatArray:
    """Log pdf of the exponentially-modified Gaussian.

    The distribution of a Gaussian (``mu``, ``sigma``) plus an
    independent exponential with scale ``tau``. All arguments broadcast.
    """
    x, mu, sigma, tau = (np.asarray(v, dtype=float) for v in (x, mu, sigma, tau))
    return np.asarray(
        -np.log(tau) + (mu - x) / tau + 0.5 * (sigma / tau) ** 2 + log_ndtr((x - mu) / sigma - sigma / tau),
        dtype=float,
    )


def exgauss_logsf(x: ArrayLike, mu: ArrayLike, sigma: ArrayLike, tau: ArrayLike) -> FloatArray:
    """Log survival function, log P(X > x), of the exponentially-modified
    Gaussian. All arguments broadcast.
    """
    x, mu, sigma, tau = (np.asarray(v, dtype=float) for v in (x, mu, sigma, tau))
    z = (x - mu) / sigma
    log_term = -(x - mu) / tau + 0.5 * (sigma / tau) ** 2 + log_ndtr(z - sigma / tau)
    cdf = np.exp(log_ndtr(z)) - np.exp(log_term)
    return np.asarray(np.log1p(-np.clip(cdf, 0.0, 1 - 1e-12)), dtype=float)


def estimate_floor(
    d: ArrayLike,
    bandwidth: float = 0.2,
    min_frac: float = 0.1,
    min_core: int = 5,
    window: float = 0.5,
    max_halfwidth: float = 1.0,
    min_halfwidth: float = 0.1,
    stat: float | str = 0.1,
) -> float:
    """Estimate the 'typical minimum' of ``d = visit_gap - slew_model``
    for one night.

    The floor is the lowest well-populated cluster of ``d`` (the
    "core"): isolated low outliers are skipped, and populations above
    the floor are never reached.

    Parameters
    ----------
    d
        Values of visit_gap - slew_model for one night (seconds).
    bandwidth
        Gaussian kernel width for the density estimate (seconds).
    min_frac
        Minimum fraction of the night's points within ``window`` of a
        density peak for that peak to count as the core.
    min_core
        Minimum number of points for a peak to count as the core.
    window
        Half-width used to count points around a density peak.
    max_halfwidth, min_halfwidth
        Limits on the half-width of the refined core.
    stat
        Summary of the core: a quantile (default 0.1) or "median".

    Returns
    -------
    floor : `float`
        The night's floor (seconds); NaN if ``d`` is empty.
    """
    vals = np.sort(np.asarray(d, dtype=float))
    n = len(vals)
    if n == 0:
        return float("nan")
    grid = np.arange(vals[0] - 3 * bandwidth, vals[-1] + 3 * bandwidth, bandwidth / 5)
    dens = np.exp(-0.5 * ((grid[:, None] - vals[None, :]) / bandwidth) ** 2).sum(axis=1)
    peaks = np.where((dens[1:-1] >= dens[:-2]) & (dens[1:-1] > dens[2:]))[0] + 1
    center = float(grid[np.argmax(dens)])
    for p in peaks:  # ascending in d
        if np.sum(np.abs(vals - grid[p]) <= window) >= max(min_core, min_frac * n):
            center = float(grid[p])
            break
    core = vals[np.abs(vals - center) <= window]
    for _ in range(20):
        med = np.median(core)
        mad = 1.4826 * np.median(np.abs(core - med))
        halfwidth = np.clip(3 * mad, min_halfwidth, max_halfwidth)
        new_core = vals[np.abs(vals - med) <= halfwidth]
        if len(new_core) == 0 or np.array_equal(new_core, core):
            break
        core = new_core
    if stat == "median":
        return float(np.median(core))
    return float(np.quantile(core, float(stat)))


class PeakMixture:
    """Mixture of truncated exponentially-modified Gaussian peaks.

    ``p(r | s) = sum_k w_k(s) ExGauss(r; mu_k, sigma_k(s), tau_k(s))``,
    with each peak truncated below at ``lower`` (per point) and
    renormalized. Peak locations ``mu_k`` do not depend on ``s``.

    Parameters
    ----------
    n_peaks
        Number of peaks.
    weight_degree
        Degree of the polynomial in z(s) for the peak weights (softmax);
        0 means the weights do not depend on ``s``.
    width_trend
        If True, log sigma and log tau are linear in z(s).
    s_transform
        "log" (z is the standardized log s) or "linear".
    """

    def __init__(
        self,
        n_peaks: int = 1,
        weight_degree: int = 0,
        width_trend: bool = False,
        s_transform: str = "log",
    ) -> None:
        self.K = int(n_peaks)
        self.D = int(weight_degree)
        self.width_trend = bool(width_trend)
        self.s_transform = s_transform
        self.zloc = 0.0
        self.zscale = 1.0
        self.zrange: tuple[float, float] | None = None
        self.theta: FloatArray = np.zeros(self.n_params())
        self.nll = float("nan")
        self.bic = float("nan")
        self.n_obs = 0
        self.converged = False

    @property
    def uses_s(self) -> bool:
        """True if the mixture depends on the covariate ``s``."""
        return self.D > 0 or self.width_trend

    def n_params(self) -> int:
        """Number of free parameters."""
        K, D = self.K, self.D
        return 1 + (K - 1) + 2 * K + (K - 1) * (D + 1) + (2 if self.width_trend else 0)

    def _unpack(self, th: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
        K, D = self.K, self.D
        mu = th[0] + np.concatenate([[0.0], np.cumsum(np.exp(th[1:K]))])
        i = K
        lsig = th[i : i + K]
        i += K
        ltau = th[i : i + K]
        i += K
        W = th[i : i + (K - 1) * (D + 1)].reshape(K - 1, D + 1)
        i += (K - 1) * (D + 1)
        bs, bt = (float(th[i]), float(th[i + 1])) if self.width_trend else (0.0, 0.0)
        return mu, lsig, ltau, W, bs, bt

    def _z(self, s: ArrayLike | None, n: int) -> FloatArray:
        if not self.uses_s:
            return np.zeros(n)
        if s is None:
            raise ValueError("this PeakMixture needs the covariate s")
        sv = np.broadcast_to(np.asarray(s, dtype=float), (n,))
        x = np.log(np.maximum(sv, 1e-6)) if self.s_transform == "log" else sv
        z = (x - self.zloc) / self.zscale
        if self.zrange is not None:
            z = np.clip(z, *self.zrange)
        return np.asarray(z, dtype=float)

    def _log_weights(self, z: FloatArray, W: FloatArray) -> FloatArray:
        logits = np.vander(z, self.D + 1, increasing=True) @ W.T
        logits = np.column_stack([np.zeros(len(z)), logits])
        return np.asarray((logits - logsumexp(logits, axis=1, keepdims=True)).T, dtype=float)

    def _widths(self, z: FloatArray, th: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        mu, lsig, ltau, W, bs, bt = self._unpack(th)
        sig = np.exp(lsig[:, None] + bs * z[None, :])
        tau = np.maximum(np.exp(ltau[:, None] + bt * z[None, :]), 1e-4)
        return mu, sig, tau, W

    def _comp_logpdf(self, r: FloatArray, z: FloatArray, lower: FloatArray, th: FloatArray) -> FloatArray:
        mu, sig, tau, W = self._widths(z, th)
        lp = exgauss_logpdf(r[None, :], mu[:, None], sig, tau) - exgauss_logsf(
            lower[None, :], mu[:, None], sig, tau
        )
        lp = np.where(r[None, :] >= lower[None, :], lp, -np.inf)
        return self._log_weights(z, W) + lp

    def _nll(self, th: FloatArray, r: FloatArray, z: FloatArray, lower: FloatArray) -> float:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            v = -float(np.sum(logsumexp(self._comp_logpdf(r, z, lower, th), axis=0)))
        # Bad trial parameters during optimization are simply rejected.
        return v if np.isfinite(v) else 1e300

    def _init(self, r: FloatArray, rng: np.random.Generator) -> FloatArray:
        K = self.K
        lo, hi = np.quantile(r, [0.02, 0.98])
        locs = np.sort(rng.uniform(lo, hi, K))
        locs[0] = np.quantile(r, 0.1) + 0.2 * rng.standard_normal()
        locs = np.maximum.accumulate(locs) + 0.05 * np.arange(K)
        spread = max((hi - lo) / (4 * K), 0.05)
        th = np.concatenate(
            [
                [locs[0]],
                np.log(np.diff(locs)),
                np.full(K, np.log(spread)),
                np.full(K, np.log(spread)),
                np.zeros((K - 1) * (self.D + 1)),
            ]
        )
        if self.width_trend:
            th = np.concatenate([th, [0.0, 0.0]])
        return th

    def fit(
        self,
        r: ArrayLike,
        s: ArrayLike | None = None,
        lower: ArrayLike = -1.0,
        n_restarts: int = 6,
        seed: int = 0,
    ) -> "PeakMixture":
        """Unbinned maximum-likelihood fit.

        Parameters
        ----------
        r
            Residuals to fit (seconds).
        s
            Covariate (e.g. slew model time), needed if ``uses_s``.
        lower
            Truncation point(s); scalar or one per residual.
        n_restarts
            Number of random restarts of the optimizer.
        seed
            Random seed for the restarts.

        Returns
        -------
        self : `PeakMixture`
        """
        rv = np.asarray(r, dtype=float)
        n = len(rv)
        low = np.broadcast_to(np.asarray(lower, dtype=float), (n,)).copy()
        if self.uses_s:
            if s is None:
                raise ValueError("this PeakMixture needs the covariate s")
            sv = np.asarray(s, dtype=float)
            x = np.log(sv) if self.s_transform == "log" else sv
            self.zloc, self.zscale, self.zrange = float(np.mean(x)), float(np.std(x) or 1.0), None
            zfull = self._z(sv, n)
            self.zrange = (float(zfull.min()), float(zfull.max()))
        z = self._z(s, n)
        rng = np.random.default_rng(seed)
        best: Any = None
        for _ in range(n_restarts):
            res = optimize.minimize(
                self._nll,
                self._init(rv, rng),
                args=(rv, z, low),
                method="L-BFGS-B",
                options=dict(maxiter=2000),
            )
            if best is None or res.fun < best.fun:
                best = res
        self.theta = np.asarray(best.x, dtype=float)
        self.nll = float(best.fun)
        self.converged = bool(best.success)
        self.n_obs = n
        self.bic = 2 * self.nll + self.n_params() * np.log(n)
        return self

    def logpdf(
        self,
        r: ArrayLike,
        s: ArrayLike | None = None,
        lower: ArrayLike = -1.0,
        per_component: bool = False,
    ) -> FloatArray:
        """Log density of residuals ``r`` (optionally per peak)."""
        rv = np.atleast_1d(np.asarray(r, dtype=float))
        n = len(rv)
        low = np.broadcast_to(np.asarray(lower, dtype=float), (n,))
        c = self._comp_logpdf(rv, self._z(s, n), low, self.theta)
        if per_component:
            return c
        return np.asarray(logsumexp(c, axis=0), dtype=float)

    @property
    def peak_locations(self) -> FloatArray:
        """Peak locations mu_k (seconds)."""
        return self._unpack(self.theta)[0]

    def weights_at(self, s: ArrayLike | None = None, n: int = 1) -> FloatArray:
        """Peak weights, shape (N, K), at covariate values ``s``."""
        n = len(np.atleast_1d(np.asarray(s))) if s is not None else n
        W = self._unpack(self.theta)[3]
        return np.asarray(np.exp(self._log_weights(self._z(s, n), W)).T, dtype=float)

    def widths_at(self, s: ArrayLike | None = None, n: int = 1) -> tuple[FloatArray, FloatArray]:
        """(sigma, tau), each shape (N, K), at covariate values ``s``."""
        n = len(np.atleast_1d(np.asarray(s))) if s is not None else n
        _, sig, tau, _ = self._widths(self._z(s, n), self.theta)
        return sig.T, tau.T

    def sample(
        self,
        n: int,
        s: ArrayLike | None = None,
        lower: ArrayLike = -1.0,
        rng: np.random.Generator | int | None = None,
    ) -> FloatArray:
        """Draw ``n`` residuals, respecting the truncation at ``lower``."""
        gen = np.random.default_rng(rng)
        low = np.broadcast_to(np.asarray(lower, dtype=float), (n,))
        w = self.weights_at(s, n)
        u = gen.uniform(size=n)[:, None]
        lab = (u > np.cumsum(w, axis=1)).sum(axis=1).clip(0, self.K - 1)
        sig, tau = self.widths_at(s, n)
        idx = np.arange(n)
        mu, sg, ta = self.peak_locations[lab], sig[idx, lab], tau[idx, lab]
        r = np.full(n, -np.inf)
        todo = np.ones(n, dtype=bool)
        for _ in range(1000):
            if not todo.any():
                break
            m = int(todo.sum())
            r[todo] = mu[todo] + sg[todo] * gen.standard_normal(m) + gen.exponential(ta[todo])
            todo = r < low
        r[todo] = low[todo]
        return r

    def describe(self, s: ArrayLike | None = None) -> str:
        """One-line description of peaks, weights and widths."""
        w = self.weights_at(s)
        sig, tau = self.widths_at(s)
        return (
            f"peaks at {np.round(self.peak_locations, 2)}, weights {np.round(w[0], 3)}, "
            f"sigma {np.round(sig[0], 2)}, tau {np.round(tau[0], 2)}"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation."""
        return dict(
            K=self.K,
            D=self.D,
            width_trend=self.width_trend,
            s_transform=self.s_transform,
            zloc=self.zloc,
            zscale=self.zscale,
            zrange=list(self.zrange) if self.zrange is not None else None,
            theta=[float(v) for v in self.theta],
            nll=self.nll,
            bic=float(self.bic),
            n_obs=int(self.n_obs),
            converged=self.converged,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PeakMixture":
        """Rebuild from `to_dict` output."""
        m = cls(d["K"], d["D"], d["width_trend"], d["s_transform"])
        m.zloc, m.zscale = d["zloc"], d["zscale"]
        m.zrange = (d["zrange"][0], d["zrange"][1]) if d["zrange"] is not None else None
        m.theta = np.asarray(d["theta"], dtype=float)
        m.nll, m.bic, m.n_obs, m.converged = d["nll"], d["bic"], d["n_obs"], d["converged"]
        return m


def fit_best_k(
    r: ArrayLike,
    s: ArrayLike | None = None,
    lower: ArrayLike = -1.0,
    k_range: Sequence[int] = (1, 2, 3, 4),
    weight_degree: int = 0,
    s_transform: str = "log",
    n_restarts: int = 6,
    seed: int = 0,
) -> PeakMixture:
    """Fit `PeakMixture` models over ``k_range`` and return the one with
    the lowest BIC.
    """
    n = len(np.atleast_1d(np.asarray(r)))
    fits = [
        PeakMixture(k, weight_degree if k > 1 else 0, False, s_transform).fit(
            r, s, lower, n_restarts=n_restarts, seed=seed
        )
        for k in k_range
        if n >= 10 * k
    ]
    if not fits:
        raise ValueError("too few points to fit any number of peaks")
    return min(fits, key=lambda m: m.bic)
