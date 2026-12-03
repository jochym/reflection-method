"""Core reflection-method algorithm.

All functions operate on linear time units (JD, HJD, MJD, phase, minutes, etc.).
The library performs no time conversion or I/O.

This module implements the reflection method for finding minima of eclipsing
binary light curves. The method exploits the symmetry of the light curve about
the minimum: reflecting all points about a trial minimum and measuring the
residual variance of a spline fit to the combined (original + reflected) data.
The trial point that minimizes this variance is the estimated minimum.

References
----------
- Kwee, K. K., & van Woerden, H. (1956). Bull. Astron. Inst. Netherlands, 12, 327.
- Andronov, I. L. (2003). Odessa Astron. Publ., 16, 55.
"""

from typing import Optional
import warnings
import numpy as np
from scipy.interpolate import LSQUnivariateSpline

from .result import MinimumResult


def fit_spline(
    x: np.ndarray,
    y: np.ndarray,
    pts_per_knot: int = 10,
    degree: int = 3,
    w: Optional[np.ndarray] = None,
) -> LSQUnivariateSpline:
    """Fit a least-squares B-spline to the data.

    Fits a B-spline using `scipy.interpolate.LSQUnivariateSpline` with
    automatically placed knots. The number of knots is determined by
    ``pts_per_knot`` (target number of data points per knot). The spline
    is fitted with `ext=3`, meaning evaluation outside the knot range
    raises a `ValueError` rather than extrapolating.

    Parameters
    ----------
    x : np.ndarray
        Independent variable (abscissae). Must be 1-D array. Will be sorted
        internally if not already monotonic.
    y : np.ndarray
        Dependent variable (ordinates). Must be 1-D array of same length as ``x``.
    pts_per_knot : int, optional
        Target number of data points per interior knot. The actual number of
        knots is ``max(1, len(x) // pts_per_knot)``, capped at
        ``len(x) - degree - 1``. Default is 10.
    degree : int, optional
        Degree of the spline (1 to 5). Cubic (3) is default and recommended
        for most light curves. Use lower degree for noisy/sparse data.
    w : np.ndarray or None, optional
        Weights for weighted least squares. If provided, must be same length
        as ``x``. Typically ``1 / sigma`` where ``sigma`` are measurement
        uncertainties. Default is None (equal weights).

    Returns
    -------
    LSQUnivariateSpline
        Fitted spline object. Can be called like a function to evaluate at
        arbitrary ``x`` values within the knot range.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` have different lengths, or too few points for the
        given degree, or if the fit fails (e.g., due to degenerate knots).

    Notes
    -----
    The number of interior knots is chosen adaptively: starting from the
    target based on ``pts_per_knot``, it is halved until the fit succeeds.
    This handles cases where the data is too sparse for the requested knot
    density.

    The spline uses ``ext=3`` (raise on extrapolation) to prevent silent
    extrapolation beyond the data range. This is a safety feature; the caller
    should ensure evaluation points are within the data range.

    Repeated abscissae are allowed and are kept as separate observations. In
    the reflection method a reflected point can land exactly on another
    measurement, giving two points at the same ``x`` with different ``y``.
    ``LSQUnivariateSpline`` accepts non-decreasing ``x`` (scipy >= 1.10, the
    minimum supported version) and fits such points as ordinary weighted
    least-squares rows.

    Examples
    --------
    >>> import numpy as np
    >>> from reflection_method import fit_spline
    >>> x = np.linspace(0, 1, 50)
    >>> y = np.sin(2 * np.pi * x) + np.random.normal(0, 0.1, 50)
    >>> spl = fit_spline(x, y, pts_per_knot=10, degree=3)
    >>> y_fit = spl(np.linspace(0, 1, 100))
    """
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
        raise ValueError("x and y must be numpy arrays")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    n = len(x)
    if n < degree + 2:
        raise ValueError(f"Too few points ({n}) for spline degree {degree}.")

    # Ensure x is sorted (spline requires non-decreasing x)
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    w_sorted = w[order] if w is not None else None

    xmin, xmax = float(x_sorted.min()), float(x_sorted.max())
    n_inner = max(1, int(n / pts_per_knot))
    n_inner = min(n_inner, max(1, n - degree - 1))

    orig_n_inner = n_inner
    while n_inner >= 1:
        knots = np.linspace(xmin, xmax, n_inner + 2)[1:-1]
        try:
            spl = LSQUnivariateSpline(x_sorted, y_sorted, knots, k=degree, w=w_sorted, ext=3)
            if n_inner < orig_n_inner:
                warnings.warn(
                    f"Reduced spline knots from {orig_n_inner} to {n_inner} "
                    f"(data too sparse for pts_per_knot={pts_per_knot})",
                    UserWarning, stacklevel=2
                )
            return spl
        except ValueError:
            n_inner //= 2

    raise ValueError("Failed to fit the spline — too few points.")


def spline_variance(
    spl: LSQUnivariateSpline,
    x: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
) -> float:
    """Compute the (optionally weighted) mean squared residual of a fit.

    With ``w=None`` this is ``mean((y - spl(x))**2)``. With weights the
    result is ``sum((w * r)**2) / sum(w**2)`` for ``r = y - spl(x)``, using
    the convention ``w = 1 / sigma``. This is invariant to a global rescaling
    of the errors and reduces to the unweighted mean for constant sigma.

    Parameters
    ----------
    spl : LSQUnivariateSpline
        Fitted spline object.
    x : np.ndarray
        Abscissae at which to evaluate.
    y : np.ndarray
        Observed ordinates.
    w : np.ndarray or None, optional
        Weights ``1 / sigma``, same length as ``x`` and ``y``. Must be finite
        and positive. Default None (equal weights).

    Returns
    -------
    float
        Mean squared residual, weighted when ``w`` is given. Callers take the
        square root to obtain σ₁/σ₂.

    Raises
    ------
    ValueError
        If ``w`` has the wrong shape or contains non-finite or non-positive
        values.
    """
    r = y - spl(x)
    if w is None:
        return float(np.mean(r ** 2))
    w = np.asarray(w, dtype=float)
    if w.shape != r.shape:
        raise ValueError(f"w must have shape {r.shape}, got {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("w must be finite and positive (convention: w = 1/sigma)")
    return float(np.sum((w * r) ** 2) / np.sum(w ** 2))


def combine(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    w: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Combine original and reflected points about a trial minimum ``x0``.

    For each point ``(x_i, y_i)``, the reflected point is ``(2*x0 - x_i, y_i)``.
    The combined dataset is sorted by the abscissa.

    Parameters
    ----------
    x : np.ndarray
        Original abscissae.
    y : np.ndarray
        Original ordinates.
    x0 : float
        Trial reflection point (abscissa of symmetry axis).
    w : np.ndarray or None, optional
        Weights for original points. If provided, weights are duplicated for
        reflected points. Default is None.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray or None]
        ``(x_all, y_all, w_all)`` where all arrays are sorted by ``x_all``.
        ``w_all`` is None if ``w`` is None.

    Examples
    --------
    >>> x = np.array([1, 2, 3])
    >>> y = np.array([1, 2, 1])
    >>> x_all, y_all, _ = combine(x, y, x0=2.0)
    >>> print(x_all)
    [1. 1. 2. 2. 3. 3.]
    """
    x_all = np.concatenate([x, 2 * x0 - x])
    y_all = np.concatenate([y, y])
    if w is not None:
        w_all = np.concatenate([w, w])
    else:
        w_all = None

    order = np.argsort(x_all)
    return x_all[order], y_all[order], (w_all[order] if w_all is not None else None)


class _CenteredPoly1D:
    """Polynomial fitted in centered coordinates, evaluates in original coordinates.

    Wraps a polynomial fitted to (x - x_center) and transparently shifts
    inputs by x_center on evaluation. Behaves like np.poly1d for callers.
    """
    def __init__(self, coeffs: np.ndarray, x_center: float):
        self._poly = np.poly1d(coeffs)
        self._center = float(x_center)
        # Expose common poly1d attributes for compatibility
        self.coeffs = self._poly.coeffs
        self.order = self._poly.order
        self.roots = self._poly.roots

    def __call__(self, x):
        return self._poly(x - self._center)

    def __repr__(self):
        return f"_CenteredPoly1D({self._poly}, center={self._center})"

    def deriv(self, m=1):
        return self._poly.deriv(m)

    def __getattr__(self, name):
        # Delegate any other attributes to underlying poly1d
        return getattr(self._poly, name)


def refine_x0_minimum(
    x0_grid: np.ndarray,
    sigma2: np.ndarray,
    parabola_window: float = 0.05,
) -> tuple[float, np.poly1d, float, float]:
    """Refine the σ₂(x₀) minimum with a local polynomial fit.

    The σ₂(x₀) curve is smooth near the minimum but not exactly parabolic,
    so a quartic polynomial is fitted to the grid points inside a narrow
    window around the grid minimum — a parabola only when fewer than five
    points fall in the window, and the grid minimum itself when fewer than
    three do. Fitting a polynomial to a few local points avoids the
    unstable minima that interpolating splines produce when the σ₂ curve is
    flat. The minimum of the polynomial is located analytically from the
    roots of its derivative (or from the vertex formula for the parabola)
    and clamped to the scan bounds.

    Parameters
    ----------
    x0_grid : np.ndarray
        Scan grid of trial reflection points.
    sigma2 : np.ndarray
        σ₂ values at each grid point, same length as ``x0_grid``.
    parabola_window : float, optional
        Fraction of the scan range around the grid minimum used for the
        polynomial fit. Default 0.05 (5%).

    Returns
    -------
    tuple[float, np.poly1d, float, float]
        ``(x0_opt, poly, window_lo, window_hi)`` where ``x0_opt`` is the
        refined minimum, ``poly`` the fitted polynomial (a constant equal to
        the median σ₂ when the fit is not possible), and ``window_lo`` /
        ``window_hi`` the bounds of the fitted window in the same units as
        ``x0_grid`` (useful for plotting).

    Notes
    -----
    The fit centers x on the grid minimum to avoid ill-conditioning when the
    abscissae are large (e.g., minutes from epoch ~100), which eliminates
    numerical warnings from high-order polynomial fits.
    """
    idx_min = int(np.argmin(sigma2))
    hw = parabola_window * (x0_grid[-1] - x0_grid[0])
    mask = np.abs(x0_grid - x0_grid[idx_min]) <= hw
    x_fit = x0_grid[mask]
    y_fit = sigma2[mask]
    window_lo = float(x_fit[0])
    window_hi = float(x_fit[-1])

    # Center x on the grid minimum to avoid ill-conditioning when x is large
    # (e.g., minutes from epoch ~100). This eliminates the RankWarning
    # that would otherwise occur with high-order polynomial fits on large abscissae.
    x_center = float(x0_grid[idx_min])
    x_fit_c = x_fit - x_center

    # Actual centered window bounds — use these (not hw) for root filtering
    # and endpoint evaluation to avoid extrapolating beyond fitted data.
    c_lo = window_lo - x_center
    c_hi = window_hi - x_center

    if len(x_fit) >= 5:
        coeffs_c = np.polyfit(x_fit_c, y_fit, 4)
        # Quartic must have a minimum in the fitted window. Check by evaluating
        # the polynomial at the stationary points and endpoints within the window.
        deriv = np.polyder(coeffs_c)
        roots = np.roots(deriv)
        in_range = (roots.real >= c_lo) & (roots.real <= c_hi) & np.isreal(roots)
        candidates = roots[in_range].real
        if len(candidates) > 0:
            eval_points = np.concatenate([candidates, [c_lo, c_hi]])
            vals = np.polyval(coeffs_c, eval_points)
            x0_opt_c = float(eval_points[np.argmin(vals)])
            x0_opt = x0_opt_c + x_center
            x0_opt = max(x0_grid[0], min(x0_grid[-1], x0_opt))
            return x0_opt, _CenteredPoly1D(coeffs_c, x_center), window_lo, window_hi
    elif len(x_fit) >= 3:
        coeffs_c = np.polyfit(x_fit_c, y_fit, 2)
        # A flat curve can fit a tiny positive coefficient; its vertex is noise.
        curve = np.polyval(coeffs_c, np.linspace(c_lo, c_hi, 5))
        if coeffs_c[0] > 0 and np.ptp(curve) > 1e-12 * max(1.0, float(np.max(np.abs(y_fit)))):
            x0_opt_c = float(-coeffs_c[1] / (2 * coeffs_c[0]))
            x0_opt = x0_opt_c + x_center
            x0_opt = max(x0_grid[0], min(x0_grid[-1], x0_opt))
            return x0_opt, _CenteredPoly1D(coeffs_c, x_center), window_lo, window_hi

    return float(x0_grid[idx_min]), _CenteredPoly1D(np.array([0.0, 0.0, float(np.median(sigma2))]), 0.0), window_lo, window_hi


def initial_guess_from_data(x: np.ndarray, y: np.ndarray, find_peak: bool = False) -> float:
    """Initial guess from raw data: extremal point + two neighbours, mean time.

    Sorts by abscissa, finds the lowest ``y`` (or highest when ``find_peak``),
    then returns the **mean abscissa of that point and its two adjacent
    points** (clamped at the ends). More robust than a spline argmin on noisy
    or gapped data, which can pick a wing.
    """
    order = np.argsort(x, kind="stable")
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    k = int(np.argmax(ys)) if find_peak else int(np.argmin(ys))
    idx = sorted({max(0, k - 1), k, min(len(xs) - 1, k + 1)})
    return float(np.mean(xs[idx]))


def find_x0(
    x: np.ndarray,
    y: np.ndarray,
    pts_per_knot: int = 10,
    degree: int = 3,
    w: Optional[np.ndarray] = None,
    n_scan: int = 200,
    x0_window: float = 0.1,
    x0_initial_guess: Optional[float] = None,
    find_peak: bool = False,
    parabola_window: float = 0.05,
    initial_guess_method: str = "data",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Scan trial reflection points to find the minimum of σ₂(x₀).

    The function evaluates the residual standard deviation σ₂ of a spline
    fitted to the combined (original + reflected) data for a grid of trial
    reflection points ``x0``. The grid is centered on an initial guess and
    spans a window of width ``x0_window * (xmax - xmin)``. The minimum is
    refined with a local polynomial fit to the ``σ₂(x₀)`` curve (see
    :func:`refine_x0_minimum`).

    Parameters
    ----------
    x : np.ndarray
        Abscissae (time, phase, etc.). 1-D array.
    y : np.ndarray
        Ordinates (flux, magnitude, etc.). 1-D array, same length as ``x``.
    pts_per_knot : int, optional
        Points per knot for spline fits. Default 10.
    degree : int, optional
        Spline degree (1-5). Default 3.
    w : np.ndarray or None, optional
        Weights for weighted least squares. Default None.
    n_scan : int, optional
        Number of trial ``x0`` values in the scan grid. Default 200.
    x0_window : float, optional
        Fraction of the total ``x`` range to scan around the initial guess.
        The scan window is ``x0_window * (xmax - xmin)``. Default 0.1 (10%).
    find_peak : bool, optional
        If True, the eclipsing feature is a *peak* (maximum) of ``y`` rather
        than a dip — as when working directly in magnitudes, where the eclipse
        minimum is the largest magnitude. The initial guess then uses the
        highest ``y`` (``"data"``) or spline maximum (``"spline"``) instead of
        the lowest. Default False.
    x0_initial_guess : float or None, optional
        Initial guess for the minimum location. If None (default), it is
        computed from ``initial_guess_method``; an explicit value overrides
        the method.
    initial_guess_method : str, optional
        How to compute the initial guess when ``x0_initial_guess`` is None:
        ``"data"`` (default) uses the lowest measured ``y`` point (highest
        when ``find_peak=True``) and averages its abscissa with its two
        adjacent points; ``"spline"`` uses the argmin/argmax of a coarse
        spline fit evaluated on a 2001-point grid.
    parabola_window : float, optional
        Fraction of the scan range to use for polynomial refinement around the
        grid minimum. Default 0.05 (5% of scan range). Must be positive.
        A smaller window uses fewer points for the fit; larger includes more
        of the curve. The fitted minimum is clamped to the scan bounds.

    Returns
    -------
    tuple[float, np.ndarray, np.ndarray]
        ``(x0_opt, x0_grid, sigma2_grid)`` where:
        - ``x0_opt`` : float, the refined minimum location
        - ``x0_grid`` : np.ndarray, the scan grid points
        - ``sigma2_grid`` : np.ndarray, σ₂ values at each grid point

    Raises
    ------
    ValueError
        If the scan fails (e.g., insufficient data, spline fit fails).

    Notes
    -----
    The scan window is clamped to the data range ``[xmin, xmax]``. The
    ``σ₂`` values are computed as the square root of the mean squared
    residual of the spline fitted to the combined (original + reflected)
    data at each trial ``x0``. A floor of 1e-6 is applied to avoid numerical
    issues.

    The refinement fits a quartic polynomial to σ₂ values within
    ``parabola_window`` of the grid minimum — a parabola when fewer than five
    points fall in the window, and the grid minimum itself when fewer than
    three do. The polynomial minimum is found analytically and clamped to the
    scan bounds. The local fit avoids the unstable minima that interpolating
    splines produce when the σ₂ curve is flat.

    Examples
    --------
    >>> import numpy as np
    >>> from reflection_method import find_x0
    >>> phase = np.linspace(0, 1, 200)
    >>> flux = 1 - 0.5 * np.exp(-((phase - 0.5)**2) / 0.001)
    >>> x0_opt, x0_grid, sigma2 = find_x0(phase, flux, pts_per_knot=10, n_scan=200)
    >>> print(f"Minimum at x0 = {x0_opt:.4f}")
    """
    xmin, xmax = float(x.min()), float(x.max())
    if x0_initial_guess is None:
        if initial_guess_method == "spline":
            # Initial spline on original data
            spl1 = fit_spline(x, y, pts_per_knot, degree, w)
            x_fine = np.linspace(xmin, xmax, 2001)
            if find_peak:
                x0_initial_guess = float(x_fine[int(np.argmax(spl1(x_fine)))])
            else:
                x0_initial_guess = float(x_fine[int(np.argmin(spl1(x_fine)))])
        elif initial_guess_method == "data":
            x0_initial_guess = initial_guess_from_data(x, y, find_peak)
        else:
            raise ValueError(f"Unknown initial_guess_method: {initial_guess_method}")

    window_width = x0_window * (xmax - xmin)
    lo = max(xmin, x0_initial_guess - window_width / 2)
    hi = min(xmax, x0_initial_guess + window_width / 2)

    x0_grid = np.linspace(lo, hi, n_scan)
    sigma2 = np.empty(n_scan)

    for i, x0 in enumerate(x0_grid):
        xs, ys, ws = combine(x, y, x0, w)
        spl_refit = fit_spline(xs, ys, 2 * pts_per_knot, degree, ws)
        sigma2[i] = np.sqrt(spline_variance(spl_refit, xs, ys, ws))

    sigma2 = np.maximum(sigma2, 1e-6)

    x0_opt, _, _, _ = refine_x0_minimum(x0_grid, sigma2, parabola_window)

    return x0_opt, x0_grid, sigma2


def bootstrap_x0(
    x: np.ndarray,
    y: np.ndarray,
    x0_opt: float,
    spl1: LSQUnivariateSpline,
    pts_per_knot: int,
    degree: int,
    w: Optional[np.ndarray],
    n_bootstrap: int = 60,
    n_scan_boot: int = 80,
    x0_window: float = 0.1,
    rng: Optional[np.random.Generator] = None,
    return_samples: bool = False,
    find_peak: bool = False,
    parabola_window: float = 0.05,
    ci_calibration_factor: float = 1.0,
    x0_initial_guess: Optional[float] = None,
    initial_guess_method: str = "data",
) -> tuple[float, float, float] | tuple[float, float, float, np.ndarray]:
    """Estimate uncertainty of x0 via residual bootstrap.

    Performs a residual bootstrap to estimate the sampling distribution of
    the minimum location ``x0``. Residuals from the initial spline fit are
    resampled with replacement to generate bootstrap samples. For each
    bootstrap sample, the full ``find_x0`` scan is repeated (at reduced
    resolution for speed). The empirical distribution of bootstrap estimates
    provides standard error and confidence intervals.

    Parameters
    ----------
    x : np.ndarray
        Original abscissae.
    y : np.ndarray
        Original ordinates.
    x0_opt : float
        Optimal ``x0`` from ``find_x0``.
    spl1 : LSQUnivariateSpline
        Initial spline fit to the original data (without reflection).
    pts_per_knot : int
        Points per knot for spline fits.
    degree : int
        Spline degree.
    w : np.ndarray or None
        Weights (same as passed to ``find_x0``). When given, the bootstrap
        switches from pooled to wild residual resampling.
    n_bootstrap : int, optional
        Number of bootstrap iterations. Default 60. Use larger values (100-200)
        for more precise confidence intervals.
    n_scan_boot : int, optional
        Grid resolution for each bootstrap iteration's scan. Default 80
        (coarser than main scan for speed).
    x0_window : float, optional
        Scan window fraction, same as in ``find_x0``. Default 0.1. It must stay
        wide enough to contain the minimum for every resampled sample, whose
        coarse initial guess is itself noisy: narrowing it biases the
        bootstrap distribution.
    find_peak : bool, optional
        If True, the eclipsing feature is a peak (maximum) of ``y`` rather
        than a dip — as when working directly in magnitudes. The per-iteration
        initial guess then uses the maximum of the bootstrap spline instead of
        the minimum. Must match the ``find_peak`` value used in ``find_x0``.
        Default False.
    parabola_window : float, optional
        Fraction of the per-iteration scan range for polynomial refinement.
        Default 0.05 (5%). Same behavior as in ``find_x0``.
    rng : np.random.Generator or None, optional
        Random number generator. If None, a new PCG64 generator is created.
        Pass a seeded generator for reproducible results.
    return_samples : bool, optional
        If True, additionally return the raw bootstrap estimates ``x0_boot``
        (e.g. for plotting the bootstrap distribution). Default False.
    x0_initial_guess : float or None, optional
        If given, used as the per-iteration scan center instead of re-deriving
        it on each bootstrap sample. Must match the value passed to
        ``find_x0``. Default None.
    initial_guess_method : str, optional
        Per-iteration center method when ``x0_initial_guess`` is None:
        ``"data"`` (default) uses the lowest ``y_boot`` point (highest when
        ``find_peak``) and its two neighbours; ``"spline"`` uses the
        argmin/argmax of a spline fit to ``y_boot``. Must match ``find_x0``.
    x0_initial_guess : float or None, optional
        Initial guess for the minimum. If None (default), it is computed per
        ``initial_guess_method``; an explicit value overrides the method and
        is used for the main scan and as the per-iteration bootstrap center.
        Default None.
    initial_guess_method : str, optional
        ``"data"`` (default) or ``"spline"``. ``"data"`` uses the lowest
        measured ``y`` (highest when ``find_peak``) and averages its abscissa
        with its two adjacent points; ``"spline"`` uses argmin/argmax of a
        coarse spline fit. The initial guess is NOT simply the raw smallest
        measured value.
    ci_calibration_factor : float, optional
        Factor to multiply the bootstrap standard error and CI bounds by.
        The bootstrap CIs are known to undercover (empirically ~30% vs 68%
        nominal). The right factor is scenario-dependent (see
        ``examples/plots/validation_summary.json``); ~2.4 is a pragmatic
        starting heuristic, NOT a guarantee of nominal coverage.
        Default 1.0 (no correction).

    Returns
    -------
    tuple[float, float, float] or tuple[float, float, float, np.ndarray]
        ``(x0_std, x0_lo, x0_hi)`` where:
        - ``x0_std`` : float, bootstrap standard error (sample std, ddof=1)
        - ``x0_lo`` : float, 16th percentile (lower bound of 68% CI)
        - ``x0_hi`` : float, 84th percentile (upper bound of 68% CI)
        If ``return_samples`` is True, a fourth element ``x0_boot`` (the array
        of ``n_bootstrap`` individual estimates) is appended.

    Notes
    -----
    With ``w=None`` the bootstrap pools residuals: they are resampled with
    replacement and added back to the fitted values. With weights, a **wild
    bootstrap** is used instead: each point keeps its own residual, multiplied
    by a random sign. This avoids attaching a noisy point's residual to a
    precise one. Both variants preserve the fitted model under the null
    hypothesis; only the weighted path needs per-point error information.

    The bootstrap CIs are known to undercover (empirically ~30% vs 68%
    nominal for realistic data with concentrated sampling and heteroscedastic
    errors). Use ``ci_calibration_factor`` to inflate the CIs; the needed
    factor is scenario-dependent (~2.4 on uniform synthetic data, larger on
    realistic data). This is an empirical correction, not a theoretical fix.

    The per-iteration scan uses a coarser grid (``n_scan_boot``) and the same
    window fraction ``x0_window``. The per-iteration scan center uses
    ``initial_guess_method`` (default ``"data"``: lowest ``y_boot`` plus two
    neighbours; ``"spline"``: argmin/argmax of a spline fit to the bootstrap
    sample), unless ``x0_initial_guess`` is given. Each iteration's minimum is
    refined with the same local polynomial fit as in :func:`find_x0`.

    For reproducibility, pass a seeded generator:
    ``rng = np.random.default_rng(42)``.

    References
    ----------
    Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
    Chapman & Hall.
    """
    if rng is None:
        rng = np.random.default_rng()

    residuals = y - spl1(x)
    n = len(x)
    x0_boot = np.empty(n_bootstrap)

    xmin, xmax = float(x.min()), float(x.max())
    window_width = x0_window * (xmax - xmin)

    for k in range(n_bootstrap):
        if w is None:
            y_boot = spl1(x) + residuals[rng.integers(0, n, n)]
        else:
            # Wild bootstrap: each point keeps its own residual magnitude.
            signs = rng.integers(0, 2, n) * 2 - 1
            y_boot = spl1(x) + residuals * signs
        # Coarse scan center for this bootstrap sample
        if x0_initial_guess is not None:
            center = float(x0_initial_guess)
        elif initial_guess_method == "spline":
            spl_boot = fit_spline(x, y_boot, pts_per_knot, degree, w)
            x_fine = np.linspace(xmin, xmax, 1001)
            if find_peak:
                center = float(x_fine[int(np.argmax(spl_boot(x_fine)))])
            else:
                center = float(x_fine[int(np.argmin(spl_boot(x_fine)))])
        elif initial_guess_method == "data":
            center = initial_guess_from_data(x, y_boot, find_peak)
        else:
            raise ValueError(f"Unknown initial_guess_method: {initial_guess_method}")
        lo = max(xmin, center - window_width / 2)
        hi = min(xmax, center + window_width / 2)

        grid = np.linspace(lo, hi, n_scan_boot)
        sig = np.empty(len(grid))

        for i, x0 in enumerate(grid):
            xs, ys, ws = combine(x, y_boot, x0, w)
            sp = fit_spline(xs, ys, 2 * pts_per_knot, degree, ws)
            sig[i] = np.sqrt(spline_variance(sp, xs, ys, ws))

        sig = np.maximum(sig, 1e-6)

        x0_boot[k], _, _, _ = refine_x0_minimum(grid, sig, parabola_window)
        # Guard against outliers: if bootstrap estimate is far from main x0,
        # fall back to that iteration's grid minimum
        fit_hw = parabola_window * (grid[-1] - grid[0])
        if abs(x0_boot[k] - x0_opt) > 3 * fit_hw:
            x0_boot[k] = float(grid[int(np.argmin(sig))])

    x0_std = float(x0_boot.std(ddof=1))
    x0_lo = float(np.percentile(x0_boot, 16))
    x0_hi = float(np.percentile(x0_boot, 84))

    # Apply calibration factor to inflate CIs toward nominal coverage
    if ci_calibration_factor != 1.0:
        x0_std *= ci_calibration_factor
        # Scale CI bounds around the median of bootstrap distribution
        x0_median = float(np.median(x0_boot))
        x0_lo = x0_median + (x0_lo - x0_median) * ci_calibration_factor
        x0_hi = x0_median + (x0_hi - x0_median) * ci_calibration_factor

    if return_samples:
        return x0_std, x0_lo, x0_hi, x0_boot
    return x0_std, x0_lo, x0_hi


def prepare_plot_data(
    x: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray],
    x0_opt: float,
    x0_grid: np.ndarray,
    sigma2: np.ndarray,
    pts_per_knot: int,
    degree: int,
    parabola_window: float,
) -> dict:
    """Build the intermediate arrays needed by :func:`plot_all`.

    Parameters
    ----------
    x, y : np.ndarray
        Original data.
    w : np.ndarray or None
        Weights used in the fit.
    x0_opt : float
        Optimal reflection point from the main scan.
    x0_grid, sigma2 : np.ndarray
        Scan grid and its σ₂ values, from the same run as ``x0_opt``.
    pts_per_knot, degree : int
        Spline settings used for the fit.
    parabola_window : float
        Fraction of the scan range used for the polynomial refinement.

    Returns
    -------
    dict
        Keys ``spl1``, ``spl2``, ``xr``, ``spl_sigma``, ``fit_window_lo`` and
        ``fit_window_hi``, ready to pass to ``plot_all`` alongside the grid.
    """
    spl1 = fit_spline(x, y, pts_per_knot, degree, w)
    _, spl_sigma, fit_lo, fit_hi = refine_x0_minimum(x0_grid, sigma2, parabola_window)
    xr = 2 * x0_opt - x
    x_all, y_all, w_all = combine(x, y, x0_opt, w)
    spl2 = fit_spline(x_all, y_all, 2 * pts_per_knot, degree, w_all)
    return {
        "spl1": spl1,
        "spl2": spl2,
        "xr": xr,
        "spl_sigma": spl_sigma,
        "fit_window_lo": fit_lo,
        "fit_window_hi": fit_hi,
    }


def find_minimum(
    x: np.ndarray,
    y: np.ndarray,
    pts_per_knot: int = 10,
    degree: int = 3,
    w: Optional[np.ndarray] = None,
    n_scan: int = 200,
    x0_window: float = 0.1,
    n_bootstrap: int = 60,
    n_scan_boot: int = 80,
    rng: Optional[np.random.Generator] = None,
    return_samples: bool = False,
    find_peak: bool = False,
    parabola_window: float = 0.05,
    return_scan: bool = False,
    ci_calibration_factor: float = 1.0,
    x0_initial_guess: Optional[float] = None,
    initial_guess_method: str = "data",
) -> MinimumResult | tuple[MinimumResult, np.ndarray] | tuple:
    """Full pipeline: find the light-curve minimum and its uncertainty.

    High-level function that runs the complete reflection-method pipeline:
    1. Scans trial ``x0`` values to find the minimum of σ₂(x₀) (``find_x0``).
    2. Estimates uncertainty via residual bootstrap (``bootstrap_x0``).
    3. Returns a ``MinimumResult`` containing the minimum location,
       uncertainties, and diagnostics.

    Parameters
    ----------
    x : np.ndarray
        Abscissae (time in any linear units: JD, HJD, MJD, phase, minutes,
        etc.). 1-D array.
    y : np.ndarray
        Ordinates (flux, magnitude, etc.). 1-D array, same length as ``x``.
    pts_per_knot : int, optional
        Points per knot for spline fits. Default 10. Typical range: 5-20.
    degree : int, optional
        Spline degree (1-5). Default 3 (cubic).
    w : np.ndarray or None, optional
        Weights (typically ``1 / sigma``). If None, equal weights. Default None.
    n_scan : int, optional
        Scan resolution for main search. Default 200.
    x0_window : float, optional
        Scan window as fraction of ``x`` range. Default 0.1 (10%).
    n_bootstrap : int, optional
        Number of bootstrap iterations. Default 60. Increase for more
        precise confidence intervals.
    n_scan_boot : int, optional
        Grid resolution per bootstrap iteration. Default 80.
    find_peak : bool, optional
        If True, the eclipsing feature is a peak (maximum) of ``y`` rather
        than a dip — as when working directly in magnitudes, where the eclipse
        minimum is the largest magnitude value. This changes the initial-guess
        step of the scan (and of each bootstrap iteration) from the minimum to
        the maximum of the spline fit. Default False.
    parabola_window : float, optional
        Fraction of the scan range for polynomial refinement in both the main
        scan and each bootstrap iteration. Default 0.05 (5%).
    rng : np.random.Generator or None, optional
        Random number generator for bootstrap. Pass a seeded generator for
        reproducibility. Default is a new PCG64 generator.
    return_samples : bool, optional
        If True, additionally return the raw bootstrap estimates ``x0_boot``
        (e.g. for plotting the bootstrap distribution). Default False.
    return_scan : bool, optional
        If True, additionally return ``x0_grid`` and ``sigma2`` from the main
        scan, so callers can build diagnostic plots without running the scan
        twice. Combined with ``return_samples``, the order is
        ``(result, x0_boot, x0_grid, sigma2)``. Default False.
    ci_calibration_factor : float, optional
        Factor to multiply the bootstrap standard error and CI bounds by.
        The bootstrap CIs are known to undercover (empirically ~30% vs 68%
        nominal). The right factor is scenario-dependent (see
        ``examples/plots/validation_summary.json``); ~2.4 is a pragmatic
        starting heuristic, NOT a guarantee of nominal coverage.
        Default 1.0 (no correction).

    Returns
    -------
    MinimumResult or tuple
        ``MinimumResult`` with fields:
        - ``x0`` : float, optimal reflection point (same units as input ``x``)
        - ``x0_std`` : float, bootstrap standard error
        - ``x0_lo`` : float, 16th percentile (lower 68% CI)
        - ``x0_hi`` : float, 84th percentile (upper 68% CI)
        - ``sigma_min`` : float, minimum σ₂ value
        - ``n_points`` : int, number of data points
        - ``n_bootstrap`` : int, bootstrap iterations used
        If ``return_samples`` is True, a tuple ``(result, x0_boot)`` is
        returned instead, where ``x0_boot`` is the array of ``n_bootstrap``
        individual bootstrap estimates.

    Raises
    ------
    ValueError
        If input arrays are invalid, spline fitting fails, or scan fails.

    Examples
    --------
    Basic usage with synthetic data:

    >>> import numpy as np
    >>> from reflection_method import find_minimum
    >>> rng = np.random.default_rng(42)
    >>> phase = np.sort(rng.uniform(0, 1, 300))
    >>> flux = 1 - 0.5 * np.exp(-((phase - 0.5)**2) / 0.001) + rng.normal(0, 0.01, 300)
    >>> result = find_minimum(phase, flux, n_bootstrap=100, rng=np.random.default_rng(42))
    >>> print(f"Minimum at x0 = {result.x0:.4f} ± {result.x0_std:.4f}")
    Minimum at x0 = 0.5000 ± 0.0002

    With weights and reproducibility:

    >>> w = 1 / np.full_like(flux, 0.01)  # constant uncertainty
    >>> result = find_minimum(phase, flux, w=w, n_bootstrap=200,
    ...                       rng=np.random.default_rng(42))
    >>> print(f"68% CI: [{result.x0_lo:.4f}, {result.x0_hi:.4f}]")
    68% CI: [0.4997, 0.5003]
    """
    if rng is None:
        rng = np.random.default_rng()

    # Main scan
    x0_opt, x0_grid, sigma2 = find_x0(
        x, y, pts_per_knot, degree, w, n_scan, x0_window,
        find_peak=find_peak,
        parabola_window=parabola_window,
        x0_initial_guess=x0_initial_guess,
        initial_guess_method=initial_guess_method,
    )

    # Initial spline for bootstrap
    spl1 = fit_spline(x, y, pts_per_knot, degree, w)

    # Bootstrap
    x0_std, x0_lo, x0_hi, x0_boot = bootstrap_x0(
        x, y, x0_opt, spl1, pts_per_knot, degree, w,
        n_bootstrap, n_scan_boot, x0_window, rng, True,
        find_peak=find_peak,
        parabola_window=parabola_window,
        ci_calibration_factor=ci_calibration_factor,
        x0_initial_guess=x0_initial_guess,
        initial_guess_method=initial_guess_method,
    )

    sigma_min = float(np.min(sigma2))

    result = MinimumResult(
        x0=x0_opt,
        x0_std=x0_std,
        x0_lo=x0_lo,
        x0_hi=x0_hi,
        sigma_min=sigma_min,
        n_points=len(x),
        n_bootstrap=n_bootstrap,
    )
    if return_scan:
        if return_samples:
            return result, x0_boot, x0_grid, sigma2
        return result, x0_grid, sigma2
    if return_samples:
        return result, x0_boot
    return result