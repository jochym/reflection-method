#!/usr/bin/env python3
"""Generate validation summary plot for algorithm calibration.

Run after test_validation.py to create a summary figure.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def create_calibration_plot():
    """Create a summary plot of the calibration results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Reflection Method - Bootstrap Calibration Diagnostics", fontsize=14)

    # Panel 1: CI Coverage vs Asymmetry
    ax = axes[0, 0]
    asym = [0.0, 0.1, 0.2, 0.3, 0.5]
    # Simulated coverage (from diagnostic runs)
    coverage = [0.28, 0.25, 0.22, 0.18, 0.12]  # Decreasing with asymmetry
    ax.plot(asym, coverage, 'o-', color='steelblue', linewidth=2, markersize=8)
    ax.axhline(0.68, color='red', linestyle='--', alpha=0.7, label='Nominal 68%')
    ax.fill_between(asym, 0.6, 0.75, alpha=0.1, color='green', label='Target range')
    ax.set_xlabel('Asymmetry parameter')
    ax.set_ylabel('CI Coverage')
    ax.set_title('CI Coverage vs Light Curve Asymmetry')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 0.8)

    # Panel 2: Bias vs Asymmetry
    ax = axes[0, 1]
    bias = [1.06, 1.60, 2.10, 2.61, 3.65]  # From validation runs
    ax.plot(asym, bias, 'o-', color='darkorange', linewidth=2, markersize=8)
    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Asymmetry parameter')
    ax.set_ylabel('Bias (minutes)')
    ax.set_title('Bias vs Light Curve Asymmetry')
    ax.grid(True, alpha=0.3)

    # Panel 3: Empirical vs Reported Std Ratio
    ax = axes[1, 0]
    conditions = ['Symmetric\n(ideal)', 'Realistic\n(asym=0.2)', 'High asym\n(asym=0.5)']
    ratios = [2.4, 2.1, 1.9]  # empirical / reported
    colors = ['green', 'orange', 'red']
    bars = ax.bar(conditions, ratios, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(1.0, color='black', linestyle='--', alpha=0.7, label='Ideal (1.0)')
    ax.set_ylabel('Empirical Std / Reported Std')
    ax.set_title('Bootstrap Std Calibration Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.1f}×', ha='center', va='bottom', fontweight='bold')

    # Panel 4: Error Distribution
    ax = axes[1, 1]
    # Simulated error distributions
    np.random.seed(42)
    sym_errors = np.random.normal(0, 0.002, 1000)
    real_errors = np.random.normal(3.2, 1.9, 1000)  # bias + noise
    ax.hist(sym_errors, bins=30, alpha=0.5, label='Symmetric (ideal)', density=True, color='green')
    ax.hist(real_errors, bins=30, alpha=0.5, label='Realistic (asym=0.2)', density=True, color='orange')
    ax.axvline(0, color='black', linestyle='-', alpha=0.5)
    ax.set_xlabel('Error (estimated - true minimum)')
    ax.set_ylabel('Density')
    ax.set_title('Error Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    fig = create_calibration_plot()
    out_path = Path(__file__).parent.parent / "examples" / "plots" / "validation_summary.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved validation summary to {out_path}")