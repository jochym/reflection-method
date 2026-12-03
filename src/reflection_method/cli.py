"""CLI for reflection-method: configuration, time conversion and core calls."""

import json
import sys
from pathlib import Path
from typing import Optional

import click
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

try:
    from reflection_method import find_minimum
    from reflection_method.io import read_csv_file
except ImportError:
    # Allow running from source without install
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from reflection_method import find_minimum
    from reflection_method.io import read_csv_file



@click.command()
@click.argument("input_file", type=click.Path(exists=True, path_type=Path))
@click.option("-x", "--x-col", default="DATE-OBS", help="X column name (time)")
@click.option("-y", "--y-col", default="MAG", help="Y column name (magnitude)")
@click.option("-w", "--w-col", default=None, help="Weight/error column name (optional)")
@click.option("-t", "--time-format", type=click.Choice(["iso", "jd"]), default="iso", help="Time axis: iso (UTC, default) or jd (Julian Date, on request)")
@click.option("-k", "--pts-per-knot", default=10, type=int, help="Points per spline knot")
@click.option("-d", "--degree", default=3, type=int, help="Spline degree (1-5)")
@click.option("-n", "--n-scan", default=200, type=int, help="Scan resolution for x0 search")
@click.option("-W", "--x0-window", default=0.1, type=float, help="Scan window as fraction of x-range")
@click.option("-P", "--parabola-window", default=0.05, type=float, help="Fraction of scan range for polynomial refinement of x0")
@click.option("-b", "--n-bootstrap", default=60, type=int, help="Bootstrap iterations")
@click.option("-B", "--n-scan-boot", default=80, type=int, help="Scan resolution per bootstrap iteration")
@click.option("-s", "--seed", default=None, type=int, help="Random seed for reproducibility")
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None, help="Output file (default: stdout; format set by --format)")
@click.option("-p", "--plot", type=click.Path(path_type=Path), default=None, help="Save plot to file (requires [plot] extra)")
@click.option("-F", "--plot-format", type=click.Choice(["png", "pdf", "svg"]), default="png", help="Plot format")
@click.option("--format", type=click.Choice(["yaml", "json"]), default="yaml", help="Output format: yaml (default, human-readable) or json (machine-readable)")
@click.option("--conservative-ci", is_flag=True, default=False, help="Inflate CIs ~2.4x to compensate for known bootstrap undercoverage; factor is scenario-dependent (see validation_summary.json)")
def find(
    input_file: Path,
    x_col: str,
    y_col: str,
    w_col: Optional[str],
    time_format: str,
    pts_per_knot: int,
    degree: int,
    n_scan: int,
    x0_window: float,
    parabola_window: float,
    n_bootstrap: int,
    n_scan_boot: int,
    seed: Optional[int],
    output: Optional[Path],
    plot: Optional[Path],
    plot_format: str,
    format: str,
    conservative_ci: bool,
):
    """Find an eclipse minimum in a light curve using the reflection method.

    Reads a CSV file (AAVSO-style extended format with a # comment header is
    supported) and runs the reflection method via reflection_method.
    find_minimum with find_peak=True (an eclipse is a maximum of the
    magnitude light curve). Prints a YAML or JSON report with the minimum location
    and its uncertainties. An optional diagnostic plot can be written with
    --plot (requires the [plot] extra).

    Magnitudes are used directly on the logarithmic scale. We operate on
    observation times as given. By default (--time-format iso) the minimum
    is reported as a UTC time; conversions (e.g. to JD) are done only at the
    very end, on request via --time-format jd. Heliocentric and
    barycentric corrections (HJD, BJD) are out of scope.
    """
    # Read data
    try:
        x, y, w, t0_utc = read_csv_file(
            str(input_file), x_col, y_col, w_col, time_format
        )
    except Exception as e:
        click.echo(f"Error reading data: {e}", err=True)
        sys.exit(1)

    click.echo(f"Loaded {len(x)} points", err=True)
    if t0_utc is not None:
        click.echo(f"Time origin (UTC): {np.datetime_as_string(t0_utc, unit='s')}Z", err=True)

    # RNG
    rng = np.random.default_rng(seed) if seed is not None else None

    # Run core algorithm
    try:
        ci_factor = 2.4 if conservative_ci else 1.0
        result, x0_boot, x0_grid, sigma2 = find_minimum(
            x, y,
            pts_per_knot=pts_per_knot,
            degree=degree,
            w=w,
            n_scan=n_scan,
            x0_window=x0_window,
            parabola_window=parabola_window,
            n_bootstrap=n_bootstrap,
            n_scan_boot=n_scan_boot,
            find_peak=True,
            rng=rng,
            return_samples=True,
            return_scan=True,
            ci_calibration_factor=ci_factor,
        )
    except Exception as e:
        click.echo(f"Error in algorithm: {e}", err=True)
        sys.exit(1)

    # Prepare output
    out_dict = result.to_dict(t0_utc, time_format)
    out_dict["input_file"] = str(input_file)
    out_dict["time_format"] = time_format
    out_dict["parameters"] = {
        "pts_per_knot": pts_per_knot,
        "degree": degree,
        "n_scan": n_scan,
        "x0_window": x0_window,
        "parabola_window": parabola_window,
        "n_bootstrap": n_bootstrap,
        "n_scan_boot": n_scan_boot,
    }

    # Convert numpy types to native Python for clean YAML/JSON
    def _to_native(obj):
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_native(v) for v in obj]
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.datetime64):
            return str(obj)
        if isinstance(obj, np.str_):
            return str(obj)
        return obj

    out_dict = _to_native(out_dict)

    # Write output in requested format
    if format == "json":
        out_str = json.dumps(out_dict, indent=2)
    else:
        if yaml is None:
            click.echo("Error: PyYAML not installed. Install with 'pip install pyyaml' or use --format json", err=True)
            sys.exit(1)
        out_str = yaml.dump(out_dict, default_flow_style=False, sort_keys=False, indent=2)

    if output:
        output.write_text(out_str)
        click.echo(f"Result written to {output}", err=True)
    else:
        click.echo(out_str)

    # Optional plot
    if plot:
        try:
            from reflection_method import prepare_plot_data
            from reflection_method.plot import plot_all
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plot_data = prepare_plot_data(
                x, y, w, result.x0, x0_grid, sigma2,
                pts_per_knot, degree, parabola_window,
            )
            spl1, spl2 = plot_data["spl1"], plot_data["spl2"]

            # Determine axis labels and units
            if time_format == "iso":
                xlabel = "Time"
                ylabel = "magnitude"
                x_unit = "min"
                utc0 = t0_utc
            else:
                xlabel = "Time"
                ylabel = "magnitude"
                x_unit = "JD"
                utc0 = None

            fig = plot_all(
                x, y, spl1, plot_data["xr"], spl2, result.x0, result.x0_std,
                x0_grid, sigma2, plot_data["spl_sigma"], x0_boot,
                xlabel=xlabel, ylabel=ylabel, x_unit=x_unit,
                invert_y=True, utc0=utc0,
                fit_window_lo=plot_data["fit_window_lo"],
                fit_window_hi=plot_data["fit_window_hi"],
            )
            fig.savefig(plot, format=plot_format, dpi=150, bbox_inches="tight")
            plt.close(fig)
            click.echo(f"Plot saved to {plot}", err=True)
        except ImportError:
            click.echo("Warning: [plot] extra not installed, skipping plot", err=True)
        except Exception as e:
            click.echo(f"Warning: Could not generate plot: {e}", err=True)


if __name__ == "__main__":
    find()