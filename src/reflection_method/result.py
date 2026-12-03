"""Result container for the reflection method."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


def jd_to_datetime(jd: float) -> np.datetime64:
    """Convert a Julian Date to a UTC ``datetime64``.

    Reference epoch: JD 2451545.0 corresponds to 2000-01-01T12:00:00 UTC.

    Parameters
    ----------
    jd : float
        Julian Date (geocentric, observation time).

    Returns
    -------
    np.datetime64
        The corresponding UTC timestamp (second precision).
    """
    return np.datetime64("2000-01-01T12:00:00") + np.timedelta64(
        int(round((jd - 2451545.0) * 86400)), "s"
    )


def _utc_iso(ts: np.datetime64) -> str:
    """Format a ``datetime64`` as ISO-8601 UTC (trailing ``Z``)."""
    utc_str = np.datetime_as_string(ts, unit="s", timezone="UTC")
    if utc_str.endswith("Z"):
        return utc_str
    if "T" in utc_str:
        return utc_str + "Z"
    return utc_str.replace(" ", "T") + "Z"


@dataclass(frozen=True, slots=True)
class MinimumResult:
    """Result of the reflection-method minimum finding.

    All x-values are in the **same linear time units as the input `x` array**
    (e.g., JD, HJD, MJD, phase, minutes from start). The library performs
    **no time conversion** — this is the responsibility of the caller
    (or the CLI layer).

    Attributes
    ----------
    x0 : float
        Optimal reflection point (abscissa of the symmetry axis / minimum).
        Units: same as input ``x``.
    x0_std : float
        Bootstrap standard error (sample standard deviation of bootstrap
        distribution, ddof=1). Units: same as input ``x``.
    x0_lo : float
        16th percentile of the bootstrap distribution (lower bound of the
        68% confidence interval). Units: same as input ``x``.
    x0_hi : float
        84th percentile of the bootstrap distribution (upper bound of the
        68% confidence interval). Units: same as input ``x``.
    sigma_min : float
        Minimum value of the residual standard deviation ``σ₂`` achieved
        at ``x0``. Dimensionless (same units as input ``y``).
    n_points : int
        Number of data points used in the fit.
    n_bootstrap : int
        Number of bootstrap iterations performed.

    Notes
    -----
    - The 68% confidence interval ``[x0_lo, x0_hi]`` corresponds to the
      central 68% of the bootstrap distribution, approximately equivalent
      to ±1σ for a Gaussian distribution.
    - For asymmetric bootstrap distributions, the interval is not centered
      on ``x0``; report both bounds.
    - ``x0_std`` is the sample standard deviation (ddof=1) of the bootstrap
      estimates. It may differ from ``(x0_hi - x0_lo) / 2`` for non-Gaussian
      bootstrap distributions.

    Examples
    --------
    >>> from reflection_method import MinimumResult
    >>> result = MinimumResult(
    ...     x0=2459000.5, x0_std=0.001, x0_lo=2459000.498, x0_hi=2459000.502,
    ...     sigma_min=0.005, n_points=150, n_bootstrap=100
    ... )
    >>> print(f"Minimum at JD {result.x0:.3f} ± {result.x0_std:.3f}")
    Minimum at JD 2459000.500 ± 0.001
    >>> print(f"68% CI: [{result.x0_lo:.3f}, {result.x0_hi:.3f}]")
    68% CI: [2459000.498, 2459000.502]
    """
    x0: float
    x0_std: float
    x0_lo: float
    x0_hi: float
    sigma_min: float
    n_points: int
    n_bootstrap: int

    def to_dict(
        self,
        t0_utc: Optional[np.datetime64] = None,
        time_format: str = "iso",
    ) -> dict:
        """Return a JSON-serializable report, including a UTC time when known.

        Parameters
        ----------
        t0_utc : np.datetime64 or None, optional
            Earliest observation timestamp, needed when ``x0`` is in minutes
            from that origin (``time_format="iso"``).
        time_format : str, optional
            ``"iso"`` (x0 in minutes from ``t0_utc``) or ``"jd"`` (x0 is a
            Julian Date). Default ``"iso"``.

        Returns
        -------
        dict
            Fields ``x0``, ``x0_std``, ``x0_lo``, ``x0_hi``, ``sigma_min``,
            ``n_points``, ``n_bootstrap`` and, when the minimum can be
            expressed as a UTC time, ``utc_time`` and ``utc_uncertainty_s``.
        """
        out = {
            "x0": float(self.x0),
            "x0_std": float(self.x0_std),
            "x0_lo": float(self.x0_lo),
            "x0_hi": float(self.x0_hi),
            "sigma_min": float(self.sigma_min),
            "n_points": int(self.n_points),
            "n_bootstrap": int(self.n_bootstrap),
        }
        if time_format == "jd":
            out["utc_time"] = _utc_iso(jd_to_datetime(float(self.x0)))
            out["utc_uncertainty_s"] = float(self.x0_std * 86400)
        elif t0_utc is not None:
            ts = t0_utc + np.timedelta64(int(self.x0 * 60), "s")
            out["utc_time"] = _utc_iso(ts)
            out["utc_uncertainty_s"] = float(self.x0_std * 60)
        return out
