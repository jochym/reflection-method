#!/usr/bin/env python3
"""Generate detailed validation plots for algorithm calibration."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from reflection_method import find_minimum
from tests.test_core import make_realistic_eclipsing


def generate_base_curve():
    """Generate one high-res base curve."""
    x, y, err = make_realistic_eclipsing(
        n=500, seed=42, min_time=50.0, duration=120.0,
        gap_prob=0.0, noise_base=0.001, noise_ratio=1.0, asymmetry=0.0,
    )
    return x, y


def run_sampling_experiment(base_x, base_y, concentrations, n_trials=50, n_samples=100):
    """Run sampling experiments at different concentrations."""
    results = {}
    rng = np.random.default_rng(42)
    
    for conc in concentrations:
        all_errors = []
        all_x0s = []
        
        for trial in range(n_trials):
            # Concentrated resampling
            weights = np.exp(-0.5 * ((base_x - 50.0) / 20.0)**2)
            probs = weights / weights.sum()
            
            # Adjust concentration
            if conc > 0.5:
                probs = probs ** (conc / 0.5)
                probs = probs / probs.sum()
            
            idx = np.random.default_rng(trial).choice(len(base_x), size=len(base_x)//5, replace=True, p=probs)
            x = base_x[idx]
            y = base_y[idx]
            err = np.full(len(x), 0.005)
            
            result = find_minimum(
                x, y, w=1.0/err,
                n_scan=150, n_bootstrap=40, n_scan_boot=60,
                find_peak=True, rng=np.random.default_rng(trial),
            )
            all_errors.append(result.x0 - 50.0)
            all_x0s.append(result.x0)
        
        results[conc] = {
            'errors': np.array(all_errors),
            'x0s': np.array(all_x0s),
            'bias': np.mean(all_errors),
            'std': np.std(all_errors),
        }
    
    return results


def main():
    # Generate base curve
    base_x, base_y = generate_base_curve()
    
    # Test different concentrations
    concentrations = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    results = run_sampling_experiment(base_x, base_y, concentrations)
    
    # Collect detailed bias data for each concentration
    rng = np.random.default_rng(42)
    all_biases = {}
    
    for conc in concentrations:
        trial_biases = []
        for trial in range(30):
            weights = np.exp(-0.5 * ((base_x - 50.0) / 20.0)**2)
            probs = weights / weights.sum()
            if conc > 0.5:
                probs = probs ** (conc / 0.5)
                probs = probs / probs.sum()
            
            idx = np.random.default_rng(trial).choice(len(base_x), size=100, replace=True, p=probs)
            x = base_x[idx]
            y = base_y[idx]
            err = np.full(len(x), 0.005)
            
            result = find_minimum(x, y, w=1.0/err, n_scan=150, n_bootstrap=30, n_scan_boot=60,
                                find_peak=True, rng=np.random.default_rng(1000+trial))
            all_biases.setdefault(conc, []).append(result.x0 - 50.0)
    
    # Create comprehensive figure - 9 rows, 1 column for clear stacked histograms
    fig = plt.figure(figsize=(12, 28))
    
    # === ROW 1: Bias vs Concentration with individual points ===
    ax1 = plt.subplot(9, 1, 1)
    concentrations = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    
    # Re-run with point tracking
    base_x, base_y = generate_base_curve()
    concentrations = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    all_biases = {}
    all_stds = {}
    
    for conc in concentrations:
        trial_biases = []
        for trial in range(30):
            weights = np.exp(-0.5 * ((base_x - 50.0) / 20.0)**2)
            probs = weights / weights.sum()
            if conc > 0.5:
                probs = probs ** (conc / 0.5)
                probs = probs / probs.sum()
            
            idx = np.random.default_rng(trial).choice(len(base_x), size=100, replace=True, p=probs)
            x = base_x[idx]
            y = base_y[idx]
            err = np.full(len(x), 0.005)
            
            result = find_minimum(x, y, w=1.0/err, n_scan=150, n_bootstrap=30, n_scan_boot=60,
                                find_peak=True, rng=np.random.default_rng(1000+trial))
            all_biases.setdefault(conc, []).append(result.x0 - 50.0)
    
    for conc in concentrations:
        biases = all_biases[conc]
        ax1.scatter([conc]*len(biases), biases, alpha=0.5, s=20, color='steelblue')
        ax1.scatter(conc, np.mean(biases), color='red', s=80, marker='D', zorder=5, label='Mean' if conc == concentrations[0] else "")
        ax1.errorbar(conc, np.mean(biases), yerr=np.std(biases), 
                    fmt='none', color='red', capsize=5, linewidth=2)
    
    ax1.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax1.set_xlabel('Sampling concentration')
    ax1.set_ylabel('Bias (minutes)')
    ax1.set_title('Bias distribution vs sampling concentration (each dot = one trial)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_ylim(-30, 30)
    
    # === ROWS 2-7: Histograms of errors at each concentration (stacked, independent y-scales) ===
    for i, conc in enumerate(concentrations):
        ax = plt.subplot(9, 1, i + 2)  # rows 2-7
        biases = all_biases[conc]
        ax.hist(biases, bins=15, alpha=0.7, color='steelblue', edgecolor='black', density=True)
        ax.axvline(0, color='black', linestyle='--', alpha=0.7)
        ax.axvline(np.mean(biases), color='red', linestyle='-', linewidth=2, label=f'Mean={np.mean(biases):.1f}')
        ax.set_xlabel('Error (minutes)')
        ax.set_ylabel('Density')
        ax.set_title(f'Concentration = {conc:.1f} (bias={np.mean(biases):.1f} min, std={np.std(biases):.1f})')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # === ROW 8: Uniform sampling histogram ===
    ax = plt.subplot(9, 1, 8)
    uniform_errors = []
    for trial in range(100):
        idx = rng.choice(len(base_x), size=100, replace=False)
        x = base_x[idx]
        y = base_y[idx]
        err = np.full(100, 0.005)
        result = find_minimum(x, y, w=1.0/err, n_scan=150, n_bootstrap=40, n_scan_boot=60,
                            find_peak=True, rng=np.random.default_rng(trial))
        uniform_errors.append(result.x0 - 50.0)
    ax.hist(uniform_errors, bins=20, alpha=0.7, color='green', edgecolor='black', density=True)
    ax.axvline(0, color='black', linestyle='--', alpha=0.7)
    ax.axvline(np.mean(uniform_errors), color='red', linestyle='-', linewidth=2)
    ax.set_xlabel('Error (minutes)')
    ax.set_ylabel('Density')
    ax.set_title(f'Uniform sampling (bias={np.mean(uniform_errors):.2f} min, std={np.std(uniform_errors):.2f})')
    ax.grid(True, alpha=0.3)
    
    # === ROW 9: Heteroscedastic errors (separate histogram with independent scale) ===
    hetero_errors = []
    for trial in range(100):
        x_full, y_full = generate_base_curve()
        idx = rng.choice(len(x_full), size=100, replace=False)
        x = x_full[idx]
        y = y_full[idx]
        phase = (x - x.min()) / (x.max() - x.min())
        err = 0.003 * (1 + 5 * 4 * phase * (1 - phase))
        result = find_minimum(x, y, w=1.0/err, n_scan=150, n_bootstrap=40, n_scan_boot=60,
                            find_peak=True, rng=np.random.default_rng(trial))
        hetero_errors.append(result.x0 - 50.0)
    
    ax = plt.subplot(9, 1, 9)
    ax.hist(hetero_errors, bins=20, alpha=0.7, color='orange', edgecolor='black', density=True)
    ax.axvline(0, color='black', linestyle='--', alpha=0.7)
    ax.axvline(np.mean(hetero_errors), color='red', linestyle='-', linewidth=2)
    ax.set_xlabel('Error (minutes)')
    ax.set_ylabel('Density')
    ax.set_title(f'Heteroscedastic errors (bias={np.mean(hetero_errors):.2f} min, std={np.std(hetero_errors):.2f})')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.suptitle('Reflection Method - Sampling Pattern Calibration Diagnostics', fontsize=14, y=0.995)
    plt.tight_layout()
    
    out_path = Path(__file__).parent.parent / "examples" / "plots" / "validation_detailed.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved detailed validation plot to {out_path}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from reflection_method import find_minimum
    from tests.test_core import make_realistic_eclipsing
    
    main()