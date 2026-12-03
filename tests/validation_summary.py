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
  examples/plots/validation_summary.png   error histograms + measured metrics
  examples/plots/validation_summary.json  measured metrics
  examples/plots/validation_outliers/     per-trial JSON + library figure for
                                          each outlier trial that was excluded

Scheduled weekly via .github/workflows/validation.yml; does not block releases.

Outlier handling
----------------
Trial-level outliers in the estimated minimum are removed *from the histogram
and summary statistics* with a robust rule: |x - median| > k * sigma_MAD with
k=3, where sigma_MAD = 1.4826 * median(|x - median|) (scaled median absolute
deviation, falling back to an IQR estimate). This is robust because median/MAD
are not inflated by the outliers themselves. Excluded trials are NOT discarded
silently: each is saved with its data, result and a diagnostic figure produced
by the library, under validation_outliers/, and counted in
`n_outliers` in the JSON. The unfiltered values are still available.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reflection_method import find_minimum, prepare_plot_data
from reflection_method.plot import plot_all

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

OUTLIER_K = 3.0


def base_curve(x, min_time=MIN_TIME, depth=DEPTH, sigma=WIDTH, baseline=1.0):
    """Noiseless symmetric dip with known minimum."""
    return baseline - depth * np.exp(-0.5 * ((x - min_time) / sigma) ** 2)


def sigma_cap(values, k=3.0):
    """Upper limit = mean + k*std (robust view; outliers clipped, not removed from metrics)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 1.0
    sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
    return float(np.mean(v) + k * sd)


def filter_outliers(values, k=OUTLIER_K):
    """Robust MAD outlier removal. Returns (cleaned, keep_mask).

    keep = |x - median| <= k * sigma_MAD, sigma_MAD = 1.4826 * MAD,
    falling back to an IQR-based scale. Not inflated by outliers themselves.
    """
    v = np.asarray(values, float)
    if len(v) == 0:
        return v, np.ones(0, bool)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        q1, q3 = np.percentile(v, [25, 75])
        scale = (q3 - q1) / 1.349 if q3 > q1 else float(np.std(v))
    if scale <= 1e-12:
        return v, np.ones(len(v), bool)
    mask = np.abs(v - med) <= k * scale
    return v[mask], mask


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
    """Run n_trials of find_minimum; collect REAL bootstrap outputs + records."""
    base_x = np.linspace(0.0, DURATION, 2000)
    base_y = base_curve(base_x)
    rng = np.random.default_rng(seed)

    records = []
    for t in range(n_trials):
        x, y, sigma = sampler(base_x, base_y, rng, n_samples)
        if len(x) < 30:
            continue
        try:
            result, x0_boot, x0_grid, sigma2 = find_minimum(
                x, y, w=1.0 / sigma,
                n_scan=150, n_bootstrap=60, n_scan_boot=80,
                find_peak=False,  # dip in flux; truth known at MIN_TIME
                rng=np.random.default_rng(t),
                return_samples=True,
                return_scan=True,
            )
        except ValueError:
            continue
        records.append({
            "x": x, "y": y, "sigma": sigma, "w": 1.0 / sigma,
            "result": result, "x0_boot": x0_boot,
            "x0_grid": x0_grid, "sigma2": sigma2,
            "err": float(result.x0 - MIN_TIME),
            "reported_std": float(result.x0_std),
            "covered": bool(result.x0_lo <= MIN_TIME <= result.x0_hi),
        })
    return records


def metrics_from(records):
    """Honest metrics; computed on MAD-filtered trials, full counts reported."""
    errs_full = np.array([r["err"] for r in records], float)
    stds_full = np.array([r["reported_std"] for r in records], float)

    errs_clean, err_mask = filter_outliers(errs_full, OUTLIER_K)
    # filter reported accuracy outliers separately for stable aggregation
    stds_clean, _ = filter_outliers(stds_full, OUTLIER_K)

    n = len(errs_clean)
    covered = np.array([r["covered"] for r in records], bool)[err_mask]
    empirical_std = float(np.std(errs_clean, ddof=1)) if n > 1 else None
    mean_reported = float(np.mean(stds_clean)) if len(stds_clean) else None
    m = {
        "n_trials_total": len(records),
        "n_trials": n,
        "n_outliers": int(len(errs_full) - n),
        "outlier_method": f"MAD k={OUTLIER_K}",
        "bias": float(np.mean(errs_clean)) if n else None,
        "empirical_std": empirical_std,
        "mean_reported_std": mean_reported,
        "median_reported_std": float(np.median(stds_clean)) if len(stds_clean) else None,
        "std_of_reported_std": float(np.std(stds_clean, ddof=1)) if len(stds_clean) > 1 else None,
        "calibration_ratio": float(empirical_std / mean_reported)
        if empirical_std is not None and mean_reported else None,
        "ci_coverage": float(np.mean(covered)) if len(covered) else None,
        "nominal_ci": 0.68,
        "rmse": float(np.sqrt(np.mean(errs_clean ** 2))) if n else None,
        # unfiltered for honesty
        "bias_full": float(np.mean(errs_full)) if len(errs_full) else None,
        "empirical_std_full": float(np.std(errs_full, ddof=1)) if len(errs_full) > 1 else None,
    }
    kept = [r for r, k in zip(records, err_mask) if k]
    dropped = [r for r, k in zip(records, err_mask) if not k]
    return m, kept, dropped


def save_outliers(dropped, out_dir, regime):
    """Persist each excluded trial + a diagnostic figure from the library."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # clear previous
    for p in out_dir.glob(f"{regime}_outlier_*.json"):
        p.unlink()
    for p in out_dir.glob(f"{regime}_outlier_*.png"):
        p.unlink()

    saved = []
    for i, r in enumerate(dropped):
        tag = f"{regime}_outlier_{i:03d}"
        x, y, w = r["x"], r["y"], r["w"]
        result = r["result"]
        x0_grid, sigma2 = r["x0_grid"], r["sigma2"]
        x0_boot = r["x0_boot"]

        info = {
            "regime": regime, "tag": tag, "x0_true": MIN_TIME,
            "x0_est": float(result.x0), "err": float(r["err"]),
            "x0_std": float(result.x0_std), "x0_lo": float(result.x0_lo),
            "x0_hi": float(result.x0_hi), "sigma_min": float(result.sigma_min),
            "n_points": int(result.n_points), "n_bootstrap": int(result.n_bootstrap),
            "n_points_trial": int(len(x)),
            "covered_true": bool(r["covered"]),
        }
        (out_dir / f"{tag}.json").write_text(json.dumps(info, indent=2))

        # library-produced diagnostic figure for inspection
        try:
            pd = prepare_plot_data(x, y, w, result.x0, x0_grid, sigma2, 10, 3, 0.05)
            fig = plot_all(
                x, y, pd["spl1"], pd["xr"], pd["spl2"], result.x0, result.x0_std,
                x0_grid, sigma2, pd["spl_sigma"], x0_boot,
                xlabel="Time", ylabel="value", x_unit="min",
                fit_window_lo=pd["fit_window_lo"], fit_window_hi=pd["fit_window_hi"],
            )
            fig.savefig(out_dir / f"{tag}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:  # don't let figure rendering hide the saved case
            (out_dir / f"{tag}.txt").write_text(f"figure generation failed: {e}")
        saved.append(info)
    return saved


def hist_panel(ax, errs, color, title, metrics, regime):
    """Error histogram + shaded reported-accuracy band + +/- sigma lines + text."""
    errs = np.asarray(errs, float)
    errs_clean, _ = filter_outliers(errs, OUTLIER_K)
    mu = float(np.mean(errs_clean)); sd = float(np.std(errs_clean, ddof=1)) if len(errs_clean) > 1 else 0.0
    lo = mu - 3 * sd; hi = mu + 3 * sd
    in_view = errs_clean[(errs_clean >= lo) & (errs_clean <= hi)]
    if len(in_view) == 0:
        in_view = errs_clean

    ax.hist(in_view, bins=np.linspace(lo, hi, 21), alpha=0.75, color=color,
            edgecolor="black", density=True)

    # shaded band: reported accuracy vs actual error, mean +/- mean reported sigma
    m = float(metrics["mean_reported_std"] or 0.0)
    sm = float(metrics["std_of_reported_std"] or 0.0)
    ax.axvspan(mu - m, mu + m, alpha=0.12, color=color, label=f"+/-mean reported sigma={m:.3g}")
    ax.axvline(mu - m, color=color, linestyle=":", linewidth=1.2)
    ax.axvline(mu + m, color=color, linestyle=":", linewidth=1.2)
    if sm > 0:
        ax.axvspan(mu - m - sm, mu - m + sm, alpha=0.06, color="purple")
        ax.axvspan(mu + m - sm, mu + m + sm, alpha=0.06, color="purple",
                   label=f"+/-std of reported sigma={sm:.3g}")

    # +/- sigma computed from trials + mean + truth
    ax.axvline(mu - sd, color="dimgray", linestyle="-.", linewidth=1.0, label=f"+/-1 sigma ({sd:.3g})")
    ax.axvline(mu + sd, color="dimgray", linestyle="-.", linewidth=1.0)
    ax.axvline(0, color="black", linestyle="--", alpha=0.7)
    ax.axvline(mu, color="red", linestyle="-", linewidth=2, label=f"mean={mu:.3g}")

    ax.set_xlim(lo, hi)
    ax.set_title(title + "\n(range = mean +/- 3 sigma; outliers removed)", fontsize=9)
    ax.set_xlabel("Error [min]"); ax.set_ylabel("Density"); ax.grid(alpha=0.3); ax.legend(fontsize=7)


def metric_lines(m, name):
    return "\n".join([
        f"[{name}]  n={m['n_trials']}/{m['n_trials_total']}  (outliers removed: {m['n_outliers']}, {m['outlier_method']})",
        f"  bias                 = {m['bias']:.4g}   (full {m['bias_full']:.4g})",
        f"  empirical sigma      = {m['empirical_std']:.4g}   (full {m['empirical_std_full']:.4g})",
        f"  mean reported sigma  = {m['mean_reported_std']:.4g}",
        f"  std of reported sig  = {m['std_of_reported_std']:.4g}",
        f"  calibration ratio    = {m['calibration_ratio']:.3g}  (1.0 = calibrated)",
        f"  CI coverage          = {m['ci_coverage']:.3f}  (nominal {m['nominal_ci']})",
        f"  RMSE                 = {m['rmse']:.4g}",
        "  NOTE: sigma lines + reported band on the histogram; per-trial",
        "        reported sigma does NOT predict per-trial error.",
    ])


def main():
    ideal_records = run_trials(sample_ideal, seed=12345)
    real_records = run_trials(sample_realistic, seed=12345)

    ideal, ideal_kept, ideal_dropped = metrics_from(ideal_records)
    real, real_kept, real_dropped = metrics_from(real_records)

    out_dir = ROOT / "examples" / "plots" / "validation_outliers"
    saved_ideal = save_outliers(ideal_dropped, out_dir, "uniform")
    saved_real = save_outliers(real_dropped, out_dir, "realistic")

    # 2x2: histograms on top, text under each
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle("Reflection method - bootstrap calibration on realistic synthetic data",
                 fontsize=13)

    ideal_errs = np.array([r["err"] for r in ideal_kept], float)
    real_errs = np.array([r["err"] for r in real_kept], float)

    hist_panel(axes[0, 0], ideal_errs, "green",
               "Error (x0_est - true)\nuniform, constant noise, no gaps", ideal, "uniform")
    hist_panel(axes[0, 1], real_errs, "orange",
               "Error (x0_est - true)\nnon-uniform + per-point error + gaps", real, "realistic")

    axes[1, 0].axis("off"); axes[1, 0].set_title("uniform / no-gap", fontsize=10)
    axes[1, 0].text(0.0, 1.0, metric_lines(ideal, "uniform/no-gap"), va="top", ha="left",
                    family="monospace", fontsize=8, transform=axes[1, 0].transAxes)
    axes[1, 1].axis("off"); axes[1, 1].set_title("realistic", fontsize=10)
    axes[1, 1].text(0.0, 1.0, metric_lines(real, "realistic"), va="top", ha="left",
                    family="monospace", fontsize=8, transform=axes[1, 1].transAxes)

    plt.tight_layout(rect=(0, 0, 1, 0.97))

    out_png = ROOT / "examples" / "plots" / "validation_summary.png"
    out_json = ROOT / "examples" / "plots" / "validation_summary.json"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    summary = {"uniform_no_gap": ideal, "realistic": real,
               "outliers_saved": {"uniform": len(saved_ideal), "realistic": len(saved_real)}}
    out_json.write_text(json.dumps(summary, indent=2))

    print("=== measured (real bootstrap outputs; MAD outliers removed from stats; saved separately) ===")
    print(json.dumps(summary, indent=2))
    print(f"saved {out_png}")
    print(f"saved {out_json}")
    print(f"outlier artifacts in {out_dir}")


if __name__ == "__main__":
    main()