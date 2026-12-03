#!/usr/bin/env python3
"""Quickstart example for reflection-method.

Run with: python examples/quickstart.py

This example demonstrates the library on a realistic synthetic light curve
that mimics ground-based observations (gaps, heteroscedastic errors,
asymmetric eclipse). For a minimal "hello world" see the docstring of
`reflection_method.find_minimum`.
"""

import numpy as np
from reflection_method import find_minimum


def make_realistic_eclipsing(
    n: int = 100,
    seed: int = 42,
    min_time: float = 50.0,
    duration: float = 120.0,
    gap_prob: float = 0.1,
    max_gap: float = 15.0,
    noise_base: float = 0.005,
    noise_ratio: float = 3.0,
    asymmetry: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic eclipsing light curve mimicking ground-based observations.

    Returns (x_minutes, y_magnitude, magnitude_errors) where x is minutes from start,
    y is magnitude (eclipse = maximum), mag_err is per-point photometric error.

    Features mimicking real AAVSO data:
    - Observations only during a single night (duration window)
    - Gaps from weather, meridian flip, etc. (gap_prob, max_gap)
    - Heteroscedastic errors: larger near edges/airmass, smaller near meridian (noise_ratio)
    - Asymmetric eclipse shape from limb darkening / stellar spots (asymmetry)
    - Magnitude scale (eclipse = maximum)
    """
    rng = np.random.default_rng(seed)

    t_start = 0.0
    t_end = duration

    n_raw = int(n / (1 - gap_prob)) + 30

    eclipse_width = 60.0
    eclipse_start = min_time - eclipse_width / 2
    eclipse_end = min_time + eclipse_width / 2
    n_eclipse = max(20, int(n * 0.3))

    n_uniform = n_raw - n_eclipse
    x_uniform = np.sort(rng.uniform(t_start, t_end, n_uniform)) if n_uniform > 0 else np.array([])
    x_eclipse = np.sort(rng.uniform(eclipse_start, eclipse_end, n_eclipse))
    x_raw = np.sort(np.concatenate([x_uniform, x_eclipse]))

    keep = np.ones(len(x_raw), dtype=bool)
    i = 0
    while i < len(x_raw):
        if rng.random() < gap_prob:
            gap_len = rng.integers(2, max(3, int(len(x_raw) * max_gap / duration)))
            keep[i:min(i + gap_len, len(x_raw))] = False
            i += gap_len
        i += 1
    x = x_raw[keep]

    if len(x) > n:
        idx = rng.choice(len(x), n, replace=False)
        x = np.sort(x[idx])
    x = np.sort(x)

    depth_flux = 0.6
    sigma_left = 8.0
    sigma_right = 10.0
    if asymmetry > 0:
        sigma_right *= (1 + asymmetry)

    dt = x - min_time
    flux = np.where(
        dt < 0,
        1.0 - depth_flux * np.exp(-dt**2 / (2 * sigma_left**2)),
        1.0 - depth_flux * np.exp(-dt**2 / (2 * sigma_right**2)),
    )

    phase_in_night = (x - t_start) / duration
    err_mag = noise_base * (1 + noise_ratio * 4 * phase_in_night * (1 - phase_in_night))
    err_mag *= rng.uniform(0.8, 1.2, len(x))

    mag_const = 11.5 + 2.5 * np.log10(1.0 - depth_flux)
    y = mag_const - 2.5 * np.log10(np.maximum(flux, 1e-10))

    y += rng.normal(0.0, err_mag)

    return x, y, err_mag

# Generate a realistic eclipsing light curve (mimics AAVSO data)
# Returns (x_minutes, y_magnitude, magnitude_errors)
x, y, err = make_realistic_eclipsing(
    n=100, seed=42, min_time=50.0, duration=120.0,
    gap_prob=0.1, noise_base=0.005, noise_ratio=4.0, asymmetry=0.2,
)
w = 1.0 / err  # weights = 1 / sigma

# Find minimum on magnitude scale (eclipse = maximum of magnitude)
result = find_minimum(
    x, y,
    pts_per_knot=10,
    degree=3,
    n_scan=200,
    n_bootstrap=60,
    n_scan_boot=80,
    w=w,
    find_peak=True,
    rng=np.random.default_rng(123)
)

print(f"Minimum at x0 = {result.x0:.2f} ± {result.x0_std:.2f} min")
print(f"68% CI: [{result.x0_lo:.2f}, {result.x0_hi:.2f}] min")
print(f"Sigma min: {result.sigma_min:.4f}")
print(f"N points: {result.n_points}, Bootstrap iterations: {result.n_bootstrap}")

# With real AAVSO data, use the CLI (magnitudes handled directly):
# reflection-method data.csv -x DATE-OBS -y MAG -w MAG_ERR -t iso -k 10 -d 3 -b 60 -s 42 -p output.png