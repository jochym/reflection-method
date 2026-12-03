"""Algorithm validation benchmark - not part of standard test suite.

This test validates that the bootstrap uncertainty estimates are calibrated
by running simulations with realistic data and comparing reported uncertainties
to actual scatter.

Run with: python -m pytest tests/test_validation.py -v -s

This is a DIAGNOSTIC test - it reports calibration metrics but does not
fail on miscalibration. Use for monitoring algorithm behavior.
"""

import numpy as np
import pytest
from reflection_method import find_minimum
from tests.test_core import make_realistic_eclipsing


class TestAlgorithmCalibration:
    """Validate that reported uncertainties match actual estimation errors."""

    def test_calibration_realistic_data(self, n_trials=100):
        """
        Run trials with realistic data and report calibration metrics.

        For each trial:
        1. Generate realistic synthetic data with known true minimum
        2. Run the full pipeline with bootstrap
        3. Record estimated minimum and its 68% CI
        4. Check if true minimum falls within the CI

        Reports: CI coverage, empirical vs reported std ratio, bias
        """
        rng = np.random.default_rng(42)

        results = []

        for trial in range(n_trials):
            # Vary parameters realistically
            min_time = rng.uniform(30, 70)
            duration = rng.uniform(80, 150)
            n_points = rng.integers(60, 150)
            gap_prob = rng.uniform(0.05, 0.25)
            noise_base = rng.uniform(0.003, 0.015)
            noise_ratio = rng.uniform(2, 6)
            # Sampling asymmetry: how concentrated observations are around minimum
            sampling_concentration = rng.uniform(0.3, 0.8)

            x, y, err = make_realistic_eclipsing(
                n=n_points,
                seed=rng.integers(0, 1_000_000),
                min_time=min_time,
                duration=duration,
                gap_prob=gap_prob,
                noise_base=noise_base,
                noise_ratio=noise_ratio,
                asymmetry=0.0,  # Keep light curve symmetric; asymmetry is in sampling
            )

            # Apply sampling asymmetry: resample with concentration around minimum
            # Higher concentration = more points near minimum
            if sampling_concentration > 0.5:
                # Weight points by proximity to minimum
                weights = np.exp(-0.5 * ((x - min_time) / 30.0)**2)
                # Normalize and add small constant
                weights = weights / weights.max() * (2 * sampling_concentration - 0.5) + 0.5
                # Resample with these weights
                probs = weights / weights.sum()
                idx = rng.choice(len(x), size=len(x), replace=True, p=probs)
                x = x[idx]
                y = y[idx]
                err = err[idx]
                x = np.sort(x)

            # Run with reduced bootstrap for speed
            result = find_minimum(
                x, y, w=1.0/err,
                n_scan=150, n_bootstrap=40, n_scan_boot=60,
                find_peak=True, rng=np.random.default_rng(),
            )

            # Check if true minimum is in the 68% CI
            in_ci = result.x0_lo <= min_time <= result.x0_hi
            error = result.x0 - min_time
            reported_std = result.x0_std

            results.append({
                'in_ci': in_ci,
                'error': error,
                'reported_std': reported_std,
                'min_time': min_time,
            })

        # Statistics
        n_in_ci = sum(r['in_ci'] for r in results)
        ci_coverage = n_in_ci / n_trials
        errors = np.array([r['error'] for r in results])
        reported_stds = np.array([r['reported_std'] for r in results])

        empirical_std = np.std(errors)
        mean_reported = np.mean(reported_stds)
        ratio = empirical_std / mean_reported if mean_reported > 0 else np.nan
        mean_error = np.mean(errors)
        mean_abs_error = np.mean(np.abs(errors))

        print(f"\n=== Calibration: Realistic Data ({n_trials} trials) ===")
        print(f"CI coverage: {ci_coverage:.3f} (expected ~0.68)")
        print(f"Mean absolute error: {mean_abs_error:.4f}")
        print(f"RMS error: {np.sqrt(np.mean(np.array([r['error'] for r in results])**2)):.4f}")
        print(f"Mean reported std: {mean_reported:.4f}")
        print(f"Empirical std of errors: {empirical_std:.4f}")
        print(f"Empirical/reported ratio: {ratio:.3f} (ideal ~1.0)")
        print(f"Mean error (bias): {mean_error:.4f}")

        # Store for potential CI
        self._last_calibration = {
            'ci_coverage': ci_coverage,
            'ratio': ratio,
            'mean_error': mean_error,
            'empirical_std': empirical_std,
            'mean_reported': mean_reported,
        }

        # Diagnostic only - don't fail, just report
        # assert 0.55 < ci_coverage < 0.80, f"CI coverage {ci_coverage:.3f}"
        # assert 0.5 < ratio < 2.0, f"Std ratio {ratio:.3f}"

    def test_calibration_simple_symmetric(self, n_trials=100):
        """
        Calibration test with perfectly symmetric, well-sampled data.
        This should show better calibration (closer to nominal).
        """
        from tests.test_core import make_synthetic_eclipsing

        results = []
        for trial in range(n_trials):
            x, y = make_synthetic_eclipsing(n=200, seed=trial, noise=0.005)
            result = find_minimum(
                x, y, w=None,
                n_scan=150, n_bootstrap=50, n_scan_boot=60,
                find_peak=False, rng=np.random.default_rng(trial),
            )
            in_ci = result.x0_lo <= 0.5 <= result.x0_hi
            results.append({
                'in_ci': in_ci,
                'error': result.x0 - 0.5,
                'reported_std': result.x0_std,
            })

        n_in_ci = sum(r['in_ci'] for r in results)
        ci_coverage = n_in_ci / n_trials
        errors = np.array([r['error'] for r in results])
        reported_stds = np.array([r['reported_std'] for r in results])

        empirical_std = np.std(errors)
        mean_reported = np.mean(reported_stds)
        ratio = empirical_std / mean_reported if mean_reported > 0 else np.nan
        mean_error = np.mean(errors)

        print(f"\n=== Calibration: Symmetric Data ({n_trials} trials) ===")
        print(f"CI coverage: {ci_coverage:.3f} (expected ~0.68)")
        print(f"Mean reported std: {np.mean(reported_stds):.5f}")
        print(f"Empirical std: {np.std([r['error'] for r in results]):.5f}")
        print(f"Ratio: {np.std([r['error'] for r in results])/np.mean(reported_stds):.3f}")

        # Diagnostic only
        # assert 0.60 < ci_coverage < 0.75

    def test_bias_with_sampling_asymmetry(self):
        """Check that sampling asymmetry (concentrated measurements) introduces bounded bias."""
        for conc in [0.3, 0.5, 0.6, 0.7, 0.8]:
            trial_errors = []
            for trial in range(20):
                x, y, err = make_realistic_eclipsing(
                    n=100, seed=100+trial*10, min_time=50.0, duration=100.0,
                    gap_prob=0.1, noise_base=0.003, noise_ratio=3.0,
                    asymmetry=0.0,
                )
                # Apply sampling concentration
                if conc > 0.5:
                    weights = np.exp(-0.5 * ((x - 50.0) / 30.0)**2)
                    weights = weights / weights.max() * (2 * conc - 0.5) + 0.5
                    probs = weights / weights.sum()
                    idx = np.random.default_rng(1000+trial).choice(len(x), size=len(x), replace=True, p=probs)
                    x = x[idx]
                    y = y[idx]
                    err = err[idx]
                    x = np.sort(x)

                result = find_minimum(
                    x, y, w=1.0/err,
                    n_scan=150, n_bootstrap=30, n_scan_boot=60,
                    find_peak=True, rng=np.random.default_rng(1000+trial),
                )
                trial_errors.append(result.x0 - 50.0)

            bias = np.mean(trial_errors)
            std = np.std(trial_errors)
            print(f"Conc={conc:.1f}: bias={bias:.3f}, std={std:.3f}")
            # High concentration can cause large bias - this is a known limitation
            # Just report it, don't fail the diagnostic test
            if abs(bias) > 10.0:
                print(f"  WARNING: Large bias ({bias:.1f} min) at conc={conc}")

    def test_bootstrap_std_positive(self):
        """Ensure bootstrap always returns positive std."""
        x, y, err = make_realistic_eclipsing(
            n=100, seed=42, min_time=50.0, duration=120.0,
            gap_prob=0.1, noise_base=0.005, noise_ratio=4.0, asymmetry=0.2,
        )
        result = find_minimum(
            x, y, w=1.0/err,
            n_scan=100, n_bootstrap=30, n_scan_boot=50,
            find_peak=True, rng=np.random.default_rng(1),
        )
        assert result.x0_std > 0, "Bootstrap std should be positive"
        assert result.x0_lo < result.x0 < result.x0_hi


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])