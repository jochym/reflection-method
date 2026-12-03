#!/usr/bin/env python3
"""Real bootstrap validation benchmark - NOT part of the standard test suite.

Generates ONE synthetic eclipsing curve with a known minimum, then runs many
trials of `find_minimum` on randomized samples of it. Realistic measurement
issues are applied per trial: non-uniform time sampling, per-point measurement
error, and missing contiguous segments (gaps). No synthetic results are
invented; every reported number comes from actual `find_minimum` output.

Run with::

    python tests/validation_summary.py

Outputs:
  examples/plots/validation_summary.png   real error histograms + calibration
  examples/plots/validation_summary.json  measured metrics

Scheduled weekly via .github/workflows/validation.yml; does not block releases.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reflection_method import find_minimum

ROOT = Path(__file__).resolve().parent.parent
MIN_TIME = 50.0
DURATION = 120.0
DEPTH = 0.5
WIDTH = 8.0
N_TRIALS = 80
N_SAMPLES = 100

# Realistic measurement issues (NOT concentration around the minimum)
SIGMA_LO = 0.003
SIGMA_HI = 0.02
GAP_PROB = 0.15
MAX_GAP = 15.0
NONUNIFORM_JITTER = 0.4  # fraction of mean spacing


def sigma_cap(values, k=3.0):
    """Upper limit = mean + k*std (robust view; outliers clipped, not removed from metrics)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 1.0
    sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
    return float(np.mean(v) + k * sd)


def base_curve(x, min_time=MIN_TIME, depth=DEPTH, sigma=WIDTH, baseline=1.0):
    """Noiseless symmetric dip with known minimum."""
    return baseline - depth * np.exp(-0.5 * ((x - min_time) / sigma) ** 2)


def sample_ideal(base_x, base_y, rng, n):
    """Uniform sampling + constant small noise + no gaps."""
    idx = rng.choice(len(base_x), size=n, replace=False)
    x = np.sort(base_x[idx])
    y = base_curve(x) + rng.normal(0.0, SIGMA_LO, n)
    sigma = np.full(n, SIGMA_LO)
    return x, y, sigma


def sample_realistic(base_x, base_y, rng, n):
    """Non-uniform times + heteroscedastic per-point error + missing segments.

    Non-uniformity is random (jittered + random gaps); it does NOT force
    concentration around the minimum. The wings remain sampled.
    """
    duration = base_x.max() - base_x.min()
    xmin = base_x.min()

    cand = np.sort(rng.uniform(xmin, xmin + duration, n * 2))

    # random contiguous gaps (weather / meridian flip / etc.)
    keep = np.ones(len(cand), dtype=bool)
    i = 0
    while i < len(cand):
        if rng.random() < GAP_PROB:
            gap_len = rng.integers(1, max(2, int(len(cand) * MAX_GAP / duration)))
            keep[i:i + gap_len] = False
            i += gap_len
        i += 1
    cand = cand[keep]

    if len(cand) > n:
        cand = np.sort(rng.choice(cand, size=n, replace=False))

    # non-uniform jitter in time (not centered on the minimum)
    mean_spacing = duration / max(len(cand), 1)
    cand = np.sort(cand + rng.normal(0.0, mean_spacing * NONUNIFORM_JITTER, len(cand)))
    cand = np.clip(cand, xmin, xmin + duration)

    y = base_curve(cand)

    # heteroscedastic per-point error; random, not tied to proximity to minimum
    sigma = rng.uniform(SIGMA_LO, SIGMA_HI, len(cand))
    sigma *= rng.uniform(0.7, 1.3, len(cand))
    y = y + rng.normal(0.0, sigma)

    return cand, y, sigma


def run_trials(sampler, n_trials=N_TRIALS, n_samples=N_SAMPLES, seed=12345):
    """Run n_trials of find_minimum; collect REAL bootstrap outputs."""
    # dense noiseless base for resampling
    base_x = np.linspace(0.0, DURATION, 2000)
    base_y = base_curve(base_x)
    rng = np.random.default_rng(seed)

    errs, stds, reported_vs_true, covered = [], [], [], []
    for t in range(n_trials):
        x, y, sigma = sampler(base_x, base_y, rng, n_samples)
        if len(x) < 30:
            continue
        try:
            result, _x0_boot = find_minimum(
                x, y, w=1.0 / sigma,
                n_scan=150, n_bootstrap=60, n_scan_boot=80,
                find_peak=False,  # dip in flux; truth known at MIN_TIME
                rng=np.random.default_rng(t),
                return_samples=True,
            )
        except ValueError:
            continue
        errs.append(result.x0 - MIN_TIME)
        stds.append(result.x0_std)
        reported_vs_true.append((result.x0_std, abs(result.x0 - MIN_TIME)))
        covered.append(result.x0_lo <= MIN_TIME <= result.x0_hi)

    errs = np.array(errs)
    stds = np.array(stds)
    covered = np.array(covered, dtype=bool)
    n = len(errs)
    metrics = {
        "n_trials": n,
        "bias": float(np.mean(errs)),
        "empirical_std": float(np.std(errs, ddof=1)) if n > 1 else None,
        "mean_reported_std": float(np.mean(stds)) if n else None,
        "std_of_reported_std": float(np.std(stds, ddof=1)) if len(stds) > 1 else None,
        "median_reported_std": float(np.median(stds)) if n else None,
        "calibration_ratio": float(np.std(errs, ddof=1) / np.mean(stds))
        if n > 1 and np.mean(stds) > 0 else None,
        "ci_coverage": float(np.mean(covered)) if n else None,
        "nominal_ci": 0.68,
        "rmse": float(np.sqrt(np.mean(errs ** 2))) if n else None,
    }
    return errs, np.array(reported_vs_true), metrics


def main():
    ideal_errs, ideal_rv, ideal = run_trials(sample_ideal, seed=12345)
    real_errs, real_rv, real = run_trials(sample_realistic, seed=12345)

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle("Reflection method - bootstrap calibration on realistic synthetic data",
                 fontsize=13)

    # (0,0) REAL error histogram, ideal sampling
    ax = axes[0, 0]
    mu = float(np.mean(ideal_errs)); sd = float(np.std(ideal_errs, ddof=1)) if len(ideal_errs) > 1 else 0.0
    lo = mu - 3 * sd; hi = mu + 3 * sd
    in_view = ideal_errs[(ideal_errs >= lo) & (ideal_errs <= hi)]
    ax.hist(in_view, bins=np.linspace(lo, hi, 21), alpha=0.75, color="green", edgecolor="black", density=True)
    ax.axvline(0, color="black", linestyle="--", alpha=0.7)
    ax.axvline(mu, color="red", linestyle="-", linewidth=2, label=f"mean={mu:.3g}")
    ax.set_xlim(lo, hi)
    ax.set_title("Error (x0_est - true) - uniform, constant noise, no gaps; range = mean +/- 3 sigma")
    ax.set_xlabel("Error [min]"); ax.set_ylabel("Density"); ax.grid(alpha=0.3); ax.legend()

    # (0,1) REAL error histogram, realistic sampling
    ax = axes[0, 1]
    mu = float(np.mean(real_errs)); sd = float(np.std(real_errs, ddof=1)) if len(real_errs) > 1 else 0.0
    lo = mu - 3 * sd; hi = mu + 3 * sd
    in_view = real_errs[(real_errs >= lo) & (real_errs <= hi)]
    ax.hist(in_view, bins=np.linspace(lo, hi, 21), alpha=0.75, color="orange", edgecolor="black", density=True)
    ax.axvline(0, color="black", linestyle="--", alpha=0.7)
    ax.axvline(mu, color="red", linestyle="-", linewidth=2, label=f"mean={mu:.3g}")
    ax.set_xlim(lo, hi)
    ax.set_title("Error (x0_est - true) - non-uniform + per-point error + gaps; range = mean +/- 3 sigma")
    ax.set_xlabel("Error [min]"); ax.set_ylabel("Density"); ax.grid(alpha=0.3); ax.legend()

    # (0,2) measured metrics
    ax = axes[0, 2]
    ax.axis("off")
    lines = ["Measured from real find_minimum outputs", ""]
    for name, m in [("uniform/no-gap", ideal), ("realistic", real)]:
        lines.append(f"[{name}]  n={m['n_trials']}")
        lines.append(f"  bias                 = {m['bias']:.4g}")
        lines.append(f"  empirical std        = {m['empirical_std']:.4g}")
        lines.append(f"  mean reported std    = {m['mean_reported_std']:.4g}")
        lines.append(f"  calibration ratio    = {m['calibration_ratio']:.3g}  (1.0 = calibrated)")
        lines.append(f"  CI coverage          = {m['ci_coverage']:.3f}  (nominal 0.68)")
        lines.append(f"  RMSE                 = {m['rmse']:.4g}")
        lines.append("")
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left",
            family="monospace", fontsize=9, transform=ax.transAxes)
    ax.set_title("Measured calibration metrics")

    # calibration scatter: reported std vs actual |error| (no outlier filtering)
    def calibration(ax, rv, title, color):
        if len(rv):
            reported = rv[:, 0]
            actual = rv[:, 1]
            ax.scatter(reported, actual, s=18, alpha=0.6, color=color, label="trials")
            limx = max(sigma_cap(reported, 3.0), 1e-9)
            limy = max(sigma_cap(actual, 3.0), 1e-9)
            diag = min(limx, limy)
            ax.plot([0, diag], [0, diag], "k--", alpha=0.7, label="y = x (calibrated)")
            ax.set_xlim(0, limx); ax.set_ylim(0, limy)
        ax.set_title(title + "\n(no correlation here is good; per-trial std doesn't predict per-trial error)")
        ax.set_xlabel("reported x0_std [min]"); ax.set_ylabel("|x0_est - true| [min]")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)

    # (1,0) calibration, ideal
    calibration(axes[1, 0], ideal_rv, "Calibration - uniform, constant noise, no gaps", "green")
    # (1,1) calibration, realistic
    calibration(axes[1, 1], real_rv, "Calibration - non-uniform + per-point error + gaps", "steelblue")

    # (1,2) compare measured distribution params vs aggregated reported accuracy
    ax = axes[1, 2]
    labels = ["mu_err", "sigma_err", "mean reported sigma", "std of reported sigma"]
    regimes = [("uniform/no-gap", ideal), ("realistic", real)]
    vals = np.array([[m["bias"], m["empirical_std"], m["mean_reported_std"], m["std_of_reported_std"]]
                     for _, m in regimes], dtype=float)
    xpos = np.arange(len(labels)); width = 0.38
    ax.bar(xpos - width/2, vals[0], width, label=regimes[0][0], color="green", alpha=0.75, edgecolor="black")
    ax.bar(xpos + width/2, vals[1], width, label=regimes[1][0], color="orange", alpha=0.75, edgecolor="black")
    ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("[min]"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    ax.set_title("Actual distribution vs reported accuracy\n(mu_err~0, sigma_err ~ mean reported sigma, stable reported sigma = good)")

    plt.tight_layout(rect=(0, 0, 1, 0.97))

    out_png = ROOT / "examples" / "plots" / "validation_summary.png"
    out_json = ROOT / "examples" / "plots" / "validation_summary.json"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    out_json.write_text(json.dumps({"uniform_no_gap": ideal, "realistic": real}, indent=2))

    print("=== measured (real bootstrap outputs) ===")
    print(json.dumps({"uniform_no_gap": ideal, "realistic": real}, indent=2))
    print(f"saved {out_png}")
    print(f"saved {out_json}")


if __name__ == "__main__":
    main()