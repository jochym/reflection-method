"""Unit tests for core reflection-method algorithm."""

import warnings

import numpy as np
import pytest
from scipy.interpolate import LSQUnivariateSpline

from reflection_method.core import (
    fit_spline,
    spline_variance,
    combine,
    find_x0,
    refine_x0_minimum,
    bootstrap_x0,
    find_minimum,
    prepare_plot_data,
)
from reflection_method.result import MinimumResult


def make_synthetic_eclipsing(
    n: int = 300,
    seed: int = 42,
    min_phase: float = 0.5,
    noise: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic eclipsing light curve with known minimum."""
    rng = np.random.default_rng(seed)
    phase = np.sort(rng.uniform(0.0, 1.0, n))

    # Primary minimum at min_phase
    primary = 0.7 * np.exp(-((phase - min_phase) ** 2) / (2 * 0.02**2))
    # Secondary minima
    secondary = 0.15 * (
        np.exp(-((phase - 0.0) ** 2) / (2 * 0.03**2))
        + np.exp(-((phase - 1.0) ** 2) / (2 * 0.03**2))
    )
    flux = 1.0 - primary - secondary + rng.normal(0.0, noise, n)
    return phase, flux


class TestFitSpline:
    def test_basic_fit(self):
        x, y = make_synthetic_eclipsing(200, seed=1)
        spl = fit_spline(x, y, pts_per_knot=10, degree=3)
        assert spl._eval_args[2] == 3
        assert len(spl.get_knots()) > 0

    def test_fit_with_weights(self):
        x, y = make_synthetic_eclipsing(200, seed=2)
        w = np.ones_like(x)
        spl = fit_spline(x, y, pts_per_knot=10, degree=3, w=w)
        assert spl._eval_args[2] == 3

    def test_fit_degree_1(self):
        x, y = make_synthetic_eclipsing(100, seed=3)
        spl = fit_spline(x, y, pts_per_knot=20, degree=1)
        assert spl._eval_args[2] == 1

    def test_too_few_points_raises(self):
        x = np.array([1.0, 2.0])
        y = np.array([1.0, 2.0])
        with pytest.raises(ValueError):
            fit_spline(x, y, degree=3)

    def test_unsorted_x_handled(self):
        x, y = make_synthetic_eclipsing(100, seed=4)
        # Shuffle
        idx = np.random.permutation(len(x))
        x_shuf, y_shuf = x[idx], y[idx]
        spl = fit_spline(x_shuf, y_shuf, pts_per_knot=10, degree=3)
        # Should work and produce reasonable values
        y_pred = spl(np.sort(x))
        assert np.all(np.isfinite(y_pred))

    def test_duplicate_abscissae_are_ordinary_data(self):
        # A reflected point can land exactly on another measurement: two
        # observations at the same x, with different y and weights.
        x = np.linspace(0.0, 4.0, 40)
        y = np.sin(x)
        w = np.linspace(0.5, 1.5, x.size)
        x_dup = np.append(x, x[17])
        y_dup = np.append(y, y[17] + 0.3)
        w_dup = np.append(w, 0.4 * w[17])

        spl = fit_spline(x_dup, y_dup, pts_per_knot=4, degree=3, w=w_dup)

        # Both rows are kept: their residuals differ by the y difference, so
        # neither point was dropped, averaged or reweighted.
        tied = x_dup == x_dup[17]
        assert np.count_nonzero(tied) == 2
        assert np.ptp((y_dup - spl(x_dup))[tied]) == pytest.approx(0.3, abs=1e-9)

        # The fit solves the same weighted least-squares problem as a single
        # merged row with W = hypot(w_i, w_j) and a w^2-weighted mean y. (The
        # merge is only used here, as the reference; fit_spline keeps the rows.)
        wi, wj = w[17], 0.4 * w[17]
        y_m = y.copy()
        w_m = w.copy()
        y_m[17] = (wi**2 * y[17] + wj**2 * (y[17] + 0.3)) / (wi**2 + wj**2)
        w_m[17] = np.hypot(wi, wj)
        ref = LSQUnivariateSpline(x, y_m, spl.get_knots()[1:-1], k=3, w=w_m, ext=3)

        xs = np.linspace(x[0], x[-1], 200)
        assert np.allclose(spl(xs), ref(xs), rtol=0, atol=1e-12)

    def test_knot_reduction_warns(self):
        # 15 points with pts_per_knot=1 ask for 11 interior knots; FITPACK
        # cannot place them, so fit_spline halves the count and warns.
        x = np.sort(np.random.default_rng(0).uniform(0, 1, 15))
        y = np.sin(x)
        with pytest.warns(UserWarning, match="Reduced spline knots from 11 to 5"):
            fit_spline(x, y, pts_per_knot=1, degree=3)

        # Dense data need no reduction, so nothing is reported.
        x, y = make_synthetic_eclipsing(100, seed=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            fit_spline(x, y, pts_per_knot=10, degree=3)


class TestSplineVariance:
    def test_variance_positive(self):
        x, y = make_synthetic_eclipsing(100, seed=5)
        spl = fit_spline(x, y, pts_per_knot=10, degree=3)
        var = spline_variance(spl, x, y)
        assert var > 0
        assert np.isfinite(var)


    def test_uniform_weights_match_unweighted(self):
        x, y = make_synthetic_eclipsing(100, seed=5)
        spl = fit_spline(x, y, pts_per_knot=10, degree=3)
        w = np.full_like(x, 100.0)  # constant sigma = 0.01

        assert spline_variance(spl, x, y, w) == pytest.approx(
            spline_variance(spl, x, y)
        )

    def test_weighted_variance_is_scale_invariant(self):
        x, y = make_synthetic_eclipsing(100, seed=6)
        spl = fit_spline(x, y, pts_per_knot=10, degree=3)
        w = 1.0 / np.linspace(0.005, 0.05, x.size)

        assert spline_variance(spl, x, y, w) == pytest.approx(
            spline_variance(spl, x, y, w / 100)
        )

    def test_weighted_variance_formula_and_direction(self):
        x = np.linspace(0, 1, 50)
        spl = fit_spline(x, np.sin(3 * x), pts_per_knot=10, degree=3)
        r = np.zeros_like(x)
        r[10] = 0.2
        y = spl(x) + r

        quiet = np.ones_like(x)
        quiet[10] = 0.1
        precise = np.ones_like(x)
        precise[10] = 10.0

        expected = np.sum((quiet * r) ** 2) / np.sum(quiet ** 2)
        assert spline_variance(spl, x, y, quiet) == pytest.approx(expected)
        # The same residual costs more at a precise point than a noisy one.
        assert spline_variance(spl, x, y, precise) > spline_variance(spl, x, y, quiet)

    def test_invalid_weights_raise(self):
        x, y = make_synthetic_eclipsing(100, seed=7)
        spl = fit_spline(x, y, pts_per_knot=10, degree=3)
        bad_weights = [
            np.zeros_like(x),
            -np.ones_like(x),
            np.full_like(x, np.nan),
            np.full_like(x, np.inf),
            np.ones(3),
        ]
        for w in bad_weights:
            with pytest.raises(ValueError):
                spline_variance(spl, x, y, w)


class TestCombine:
    def test_combine_shapes(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([1.0, 2.0, 1.5, 1.0])
        x0 = 2.5
        x_all, y_all, w_all = combine(x, y, x0)
        # x0=2.5 reflects [1,2,3,4] to [4,3,2,1], all x values appear twice
        assert len(x_all) == 8
        assert len(y_all) == 8
        assert w_all is None
        # Sorted order
        assert np.allclose(x_all, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
        # y values: sorted by x, y order for equal x is not guaranteed
        # x=1.0 -> y=[1.0, 1.0], x=2.0 -> y=[2.0, 1.5], x=3.0 -> y=[1.5, 2.0], x=4.0 -> y=[1.0, 1.0]
        assert np.allclose(y_all[0:2], [1.0, 1.0])  # x=1.0
        assert np.allclose(sorted(y_all[2:4]), [1.5, 2.0])  # x=2.0
        assert np.allclose(sorted(y_all[4:6]), [1.5, 2.0])  # x=3.0
        assert np.allclose(y_all[6:8], [1.0, 1.0])  # x=4.0

    def test_combine_with_weights(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 1.5])
        w = np.array([1.0, 0.5, 1.0])
        x0 = 2.0
        x_all, y_all, w_all = combine(x, y, x0, w)
        # x0=2.0 coincides with x=2.0
        # Original [1,2,3] reflected [3,2,1] -> combined [1,2,2,3,1,3] -> sorted [1,1,2,2,3,3]
        assert len(x_all) == 6
        assert w_all is not None
        assert len(w_all) == 6
        # Check order and values
        assert np.allclose(x_all, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
        # At x=2.0, y=2.0 appears twice (original and reflected), w=0.5 appears twice
        idx_2 = np.where(np.isclose(x_all, 2.0))[0]
        assert len(idx_2) == 2
        assert np.allclose(y_all[idx_2], [2.0, 2.0])
        assert np.allclose(w_all[idx_2], [0.5, 0.5])

    def test_combine_sorted(self):
        x = np.array([3.0, 1.0, 4.0, 2.0])
        y = np.array([1.0, 2.0, 1.5, 1.0])
        x0 = 2.5
        x_all, _, _ = combine(x, y, x0)
        assert np.all(np.diff(x_all) >= 0)


class TestFindX0:
    def test_find_x0_recovers_minimum(self):
        # Known minimum at phase=0.5
        x, y = make_synthetic_eclipsing(500, seed=10, min_phase=0.5, noise=0.005)
        x0_opt, x0_grid, sigma2 = find_x0(x, y, pts_per_knot=10, degree=3, n_scan=300)

        # Should be close to 0.5
        assert abs(x0_opt - 0.5) < 0.02
        assert len(x0_grid) == 300
        assert len(sigma2) == 300
        assert np.all(np.isfinite(sigma2))
        assert np.all(sigma2 > 0)

    def test_find_x0_different_minimum(self):
        # Minimum at phase=0.3
        x, y = make_synthetic_eclipsing(500, seed=11, min_phase=0.3, noise=0.005)
        x0_opt, _, _ = find_x0(x, y, pts_per_knot=10, degree=3, n_scan=300)
        assert abs(x0_opt - 0.3) < 0.02

    def test_find_x0_peak_on_magnitudes(self):
        # On a magnitude scale the eclipse is a *maximum* of y: without
        # find_peak the initial guess lands on the brightest point and the
        # scan window misses the eclipse entirely.
        phase, flux = make_synthetic_eclipsing(500, seed=20, min_phase=0.5, noise=0.005)
        mag = -2.5 * np.log10(np.maximum(flux, 1e-12))
        x0_wrong, _, _ = find_x0(phase, mag, pts_per_knot=10, degree=3, n_scan=300)
        x0_opt, _, _ = find_x0(phase, mag, pts_per_knot=10, degree=3, n_scan=300, find_peak=True)
        assert abs(x0_wrong - 0.5) > 0.05
        assert abs(x0_opt - 0.5) < 0.02


class TestBootstrapX0:
    def test_bootstrap_returns_uncertainties(self):
        x, y = make_synthetic_eclipsing(400, seed=12, noise=0.005)
        x0_opt, _, _ = find_x0(x, y, pts_per_knot=10, degree=3, n_scan=200)
        spl1 = fit_spline(x, y, pts_per_knot=10, degree=3)

        x0_std, x0_lo, x0_hi = bootstrap_x0(
            x, y, x0_opt, spl1,
            pts_per_knot=10, degree=3, w=None,
            n_bootstrap=30, n_scan_boot=60,  # Reduced for speed
            rng=np.random.default_rng(42)
        )

        assert x0_std > 0
        # With very tight distributions, percentiles can have small numerical bias
        # Check that true minimum (0.5) is within CI, and CI is ordered
        assert x0_lo < x0_hi
        assert x0_lo <= 0.5 <= x0_hi

    def test_pooled_bootstrap_without_weights_is_unchanged(self):
        """The w=None path must reproduce published results across platforms."""
        x, y = make_synthetic_eclipsing(200, seed=12, noise=0.005)
        x0_opt, _, _ = find_x0(x, y, n_scan=200)
        spl1 = fit_spline(x, y, pts_per_knot=10, degree=3)

        *_, samples = bootstrap_x0(
            x, y, x0_opt, spl1, 10, 3, None, 10, 50, 0.1,
            np.random.default_rng(42), True,
        )

        expected = np.array([
            0.500004359149976, 0.49934147349722463, 0.5009793380751649,
            0.5006142919414379, 0.4997494421716138, 0.5008801865236365,
            0.5005586577456372, 0.500966976754922, 0.5014046144286959,
            0.4998608663488505,
        ])
        # Last-bit rounding differs between Python/NumPy builds; 1e-12 is far
        # below the precision of any reported timing.
        np.testing.assert_allclose(samples, expected, rtol=0, atol=1e-12)

    def test_wild_bootstrap_reproducible_with_seed(self):
        x, y = make_synthetic_eclipsing(200, seed=18, noise=0.005)
        x0_opt, _, _ = find_x0(x, y, n_scan=200)
        spl1 = fit_spline(x, y, pts_per_knot=10, degree=3)
        w = np.full_like(x, 100.0)

        *_, first = bootstrap_x0(
            x, y, x0_opt, spl1, 10, 3, w, 10, 50, 0.1,
            np.random.default_rng(7), True,
        )
        *_, second = bootstrap_x0(
            x, y, x0_opt, spl1, 10, 3, w, 10, 50, 0.1,
            np.random.default_rng(7), True,
        )

        np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)

    def test_wild_bootstrap_ci_tracks_error_profile(self):
        """Smaller errors around the minimum must narrow the CI."""
        stds = []
        for sigma_min in (0.002, 0.02):
            rng = np.random.default_rng(1)
            x = np.sort(rng.uniform(0, 1, 400))
            y = 1 - 0.5 * np.exp(-((x - 0.5) ** 2) / (2 * 0.08 ** 2))
            err = np.where(np.abs(x - 0.5) < 0.06, sigma_min, 0.02)
            y = y + rng.normal(0, err)
            result = find_minimum(
                x, y, w=1 / err, n_scan=200, n_bootstrap=40,
                rng=np.random.default_rng(5),
            )
            stds.append(result.x0_std)

        assert stds[0] < stds[1]

    def test_bootstrap_reproducible_with_seed(self):
        x, y = make_synthetic_eclipsing(300, seed=13, noise=0.005)
        x0_opt, _, _ = find_x0(x, y, pts_per_knot=10, degree=3, n_scan=200)
        spl1 = fit_spline(x, y, pts_per_knot=10, degree=3)

        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)

        std1, lo1, hi1 = bootstrap_x0(x, y, x0_opt, spl1, 10, 3, None, 20, 50, 0.1, rng1)
        std2, lo2, hi2 = bootstrap_x0(x, y, x0_opt, spl1, 10, 3, None, 20, 50, 0.1, rng2)

        np.testing.assert_allclose([std1, lo1, hi1], [std2, lo2, hi2], rtol=0, atol=1e-12)


class TestFindMinimum:
    def test_full_pipeline(self):
        x, y = make_synthetic_eclipsing(500, seed=14, min_phase=0.5, noise=0.005)
        result = find_minimum(
            x, y,
            pts_per_knot=10, degree=3,
            n_scan=200, n_bootstrap=30, n_scan_boot=60,
            rng=np.random.default_rng(99)
        )

        assert isinstance(result, MinimumResult)
        assert abs(result.x0 - 0.5) < 0.02
        assert result.x0_std > 0
        # With very tight distributions, percentiles can have small numerical bias
        # Check x0 is close to true value and CI is ordered
        assert result.x0_lo < result.x0_hi
        assert abs(result.x0 - 0.5) < 0.01
        assert result.sigma_min > 0
        assert result.n_points == 500
        assert result.n_bootstrap == 30

    def test_full_pipeline_on_magnitudes(self):
        # Magnitude light curve (eclipse = peak of y) with find_peak=True
        x, y = make_synthetic_eclipsing(500, seed=21, min_phase=0.5, noise=0.005)
        mag = -2.5 * np.log10(np.maximum(y, 1e-12))
        result = find_minimum(
            x, mag,
            pts_per_knot=10, degree=3,
            n_scan=200, n_bootstrap=30, n_scan_boot=60,
            find_peak=True,
            rng=np.random.default_rng(99),
        )
        assert isinstance(result, MinimumResult)
        assert abs(result.x0 - 0.5) < 0.02

    def test_minimum_result_immutable(self):
        x, y = make_synthetic_eclipsing(100, seed=15)
        result = find_minimum(x, y, n_bootstrap=10, n_scan_boot=40, rng=np.random.default_rng(1))
        # The result dataclass is frozen
        with pytest.raises(AttributeError):
            result.x0 = 999

    def test_return_scan_feeds_prepare_plot_data(self):
        x, y = make_synthetic_eclipsing(200, seed=17)
        result, x0_boot, x0_grid, sigma2 = find_minimum(
            x, y, n_scan=80, n_bootstrap=10, n_scan_boot=40,
            return_samples=True, return_scan=True, rng=np.random.default_rng(3),
        )

        assert len(x0_grid) == len(sigma2) == 80
        assert len(x0_boot) == 10

        data = prepare_plot_data(x, y, None, result.x0, x0_grid, sigma2, 10, 3, 0.05)
        assert data["xr"].shape == x.shape
        assert np.allclose(data["xr"], 2 * result.x0 - x)
        assert data["fit_window_lo"] < data["fit_window_hi"]
        assert np.all(np.isfinite(data["spl1"](x)))

    def test_different_time_units(self):
        """Test that algorithm works with any linear time units (JD, minutes, etc.)."""
        # Generate in "days"
        x_days, y = make_synthetic_eclipsing(300, seed=16, min_phase=2.5, noise=0.005)
        # Convert to "minutes"
        x_minutes = x_days * 24 * 60

        result_days = find_minimum(x_days, y, n_bootstrap=10, n_scan_boot=40, rng=np.random.default_rng(1))
        result_min = find_minimum(x_minutes, y, n_bootstrap=10, n_scan_boot=40, rng=np.random.default_rng(1))

        # Results should scale accordingly
        assert abs(result_min.x0 - result_days.x0 * 24 * 60) < 0.1
        assert abs(result_min.x0_std - result_days.x0_std * 24 * 60) < 0.1


class TestRefineX0Minimum:
    def test_fitted_window_bounds_constrain_search(self):
        """The refinement must not leave the interval it fitted."""
        x0_grid = np.linspace(0, 10, 11)
        sigma2 = np.full(x0_grid.size, 10.0)
        # Sparse, asymmetric curve inside the fitted window (x = 3..7): the
        # quartic through these points has its lowest stationary point far
        # outside that window.
        sigma2[3:8] = [4.074, 1.245, 1.083, 1.756, 2.100]

        x0_opt, _, fit_lo, fit_hi = refine_x0_minimum(
            x0_grid, sigma2, parabola_window=0.2
        )

        np.testing.assert_allclose([fit_lo, fit_hi], [3.0, 7.0], rtol=0, atol=1e-12)
        assert fit_lo <= x0_opt <= fit_hi

        # Without the fitted-window restriction the run would jump to the far
        # stationary point (x ~ 10.2), whose value is much lower.
        mask = (x0_grid >= fit_lo) & (x0_grid <= fit_hi)
        coeffs = np.polyfit(x0_grid[mask] - 5.0, sigma2[mask], 4)
        roots = np.roots(np.polyder(coeffs))
        roots = roots[np.isreal(roots)].real
        best = float(roots[np.argmin(np.polyval(coeffs, roots))]) + 5.0
        assert best > fit_hi + 2.0
        assert np.polyval(coeffs, best - 5.0) < np.polyval(coeffs, x0_opt - 5.0)

    def test_fewer_than_three_points_returns_grid_minimum(self):
        grid = np.linspace(0, 10, 11)
        sigma2 = np.array([5., 4., 3., 4., 5., 6., 7., 8., 9., 10., 11.])

        x0_opt, poly, fit_lo, fit_hi = refine_x0_minimum(grid, sigma2, parabola_window=0.05)

        assert x0_opt == pytest.approx(2.0)
        np.testing.assert_allclose([fit_lo, fit_hi], [2.0, 2.0], rtol=0, atol=1e-12)
        assert np.allclose(poly(grid), np.median(sigma2))

    def test_three_points_use_parabola_vertex(self):
        grid = np.linspace(0, 10, 11)
        sigma2 = (grid - 4.0) ** 2 + 1.0

        x0_opt, poly, fit_lo, fit_hi = refine_x0_minimum(grid, sigma2, parabola_window=0.15)

        assert x0_opt == pytest.approx(4.0)
        assert poly.order == 2
        np.testing.assert_allclose([fit_lo, fit_hi], [3.0, 5.0], rtol=0, atol=1e-12)

    def test_five_points_use_quartic_derivative_root(self):
        grid = np.linspace(0, 10, 11)
        sigma2 = (grid - 4.0) ** 4 + 1.0

        x0_opt, poly, fit_lo, fit_hi = refine_x0_minimum(grid, sigma2, parabola_window=0.3)

        assert x0_opt == pytest.approx(4.0, abs=1e-3)
        assert poly.order == 4
        np.testing.assert_allclose([fit_lo, fit_hi], [1.0, 7.0], rtol=0, atol=1e-12)

    def test_flat_curve_falls_back_to_grid_minimum(self):
        grid = np.linspace(0, 10, 11)
        sigma2 = np.full(grid.size, 2.5)

        x0_opt, poly, fit_lo, fit_hi = refine_x0_minimum(grid, sigma2, parabola_window=0.3)

        assert x0_opt == pytest.approx(grid[0])
        np.testing.assert_allclose([fit_lo, fit_hi], [0.0, 3.0], rtol=0, atol=1e-12)
        assert np.allclose(poly(grid), 2.5)

    def test_refinement_is_translation_invariant(self):
        grid = np.linspace(0, 10, 11)
        sigma2 = (grid - 4.0) ** 4 + 1.0
        shifted = grid + 1000.0

        base, _, _, _ = refine_x0_minimum(grid, sigma2, parabola_window=0.3)
        moved, _, _, _ = refine_x0_minimum(shifted, sigma2, parabola_window=0.3)

        assert moved - base == pytest.approx(1000.0, abs=1e-8)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])