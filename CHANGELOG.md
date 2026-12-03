# Changelog

This file records every change on `main` after version 0.2.0 that can affect
code importing this package. Backward compatibility is **not** guaranteed at
this stage: each breaking change is marked as such, with the replacement API.

## Unreleased

- Added `x0_initial_guess` to `find_minimum` (forwarded to `find_x0`) and to
  `bootstrap_x0` (per-iteration scan center).
- Added `initial_guess_method` to `find_x0`, `find_minimum`, `bootstrap_x0`:
  `"data"` (**default**) uses the lowest measured `y` point (highest when
  `find_peak`) and averages its abscissa with its two adjacent points in
  time; `"spline"` uses `argmin`/`argmax` of a coarse fitted spline
  (the previous behaviour). An explicit `x0_initial_guess` overrides the
  method. **Bug fix:** a spline argmin could land on a noisy/gapped wing,
  and a narrow `x0_window` scan around it would miss the true minimum;
  `"data"` fixes this. The initial guess is NOT simply the raw smallest
  measured value.
- **Reproducibility note:** pooled `w=None` resampling is unchanged, but
  matching old published numbers bit-for-bit additionally requires
  `initial_guess_method="spline"`, since the default guessing method changed.
  Backward compatibility is not guaranteed at this stage.

- Removed the remaining exact float equality assertions from the tests; grid
  bounds, seeded reproducibility and CLI JSON values now use explicit
  tolerances.
- Added `tests/test_docs_examples.py`, a full pipeline run that produces the
  4-panel diagnostic figure embedded in the README. Set
  `REFLECTION_WRITE_DOCS=1` when running it to refresh the committed image in
  `examples/plots/`.
- README and notebook examples now follow the tested `return_scan` /
  `prepare_plot_data` path; stale CLI time formats in the notebook were fixed.

Released as `0.2.1`. Despite the patch version, this release contains
breaking API and behaviour changes; dependent projects should follow the
migration checklist below before upgrading.

## 0.2.1

### License changed from MIT to GPL-3.0-or-later — breaking for redistribution

- `LICENSE` now contains the full GNU General Public License v3 text.
- `pyproject.toml`: `license = {text = "GPL-3.0-or-later"}` and the classifier
  `License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)`.
- README and `docs/TECHNICAL.md` updated accordingly.

Dependent projects that redistribute this code must now comply with GPL v3.

### `MinimumResult` is a frozen dataclass, not a NamedTuple — breaking

`reflection_method.result.MinimumResult` is now
`@dataclass(frozen=True, slots=True)`. Field names and types are unchanged
(`x0`, `x0_std`, `x0_lo`, `x0_hi`, `sigma_min`, `n_points`, `n_bootstrap`), and
attribute access and immutability are preserved.

No longer supported:

- tuple unpacking (`x0, std, ... = result`)
- indexing (`result[0]`) and iteration
- `result._replace(...)`, `_asdict()`, `_fields`
- `tuple(result)` / `list(result)`

Replacements:

```python
# before
x0 = result[0]
# after
x0 = result.x0
```

```python
# before (CLI helper)
from reflection_method.cli import result_to_dict
data = result_to_dict(result, t0_utc, time_format)
# after (method on the result)
data = result.to_dict(t0_utc, time_format)
```

`to_dict(t0_utc=None, time_format="iso")` returns the same keys as before,
including `utc_time` and `utc_uncertainty_s` when `time_format="jd"` or when
`t0_utc` is supplied.

Helpers moved out of `reflection_method.cli`:

| Removed from `cli` | Current location |
| --- | --- |
| `result_to_dict` | `MinimumResult.to_dict` |
| `jd_to_datetime` | `reflection_method.result.jd_to_datetime` |
| `_utc_iso` | `reflection_method.result._utc_iso` (private) |

### Weights now enter the σ₂ objective — behaviour change when `w` is given

`spline_variance(spl, x, y, w=None)` has a new fourth parameter. The convention
is `w = 1 / sigma` (**not** `1 / sigma²`).

- `w=None`: unchanged, `mean((y - spl(x)) ** 2)`.
- `w` supplied: `sum((w * r) ** 2) / sum(w ** 2)` for `r = y - spl(x)`; callers
  take the square root to obtain σ₂. The result is invariant to a global
  rescaling of the errors and equals the unweighted mean for constant sigma.

`find_x0` and `bootstrap_x0` now pass the combined weights into this objective.
Consequently `MinimumResult.sigma_min` is weighted whenever `w` was supplied.
Calls with `w=None` produce the previous numbers.

`ValueError` is raised when `w` has the wrong shape or contains non-finite or
non-positive values; previously such values could silently produce NaN or an
ill-conditioned fit.

### Wild bootstrap replaces pooled resampling when `w` is given — behaviour change

`bootstrap_x0` now selects its resampling scheme from the presence of weights:

- `w=None`: pooled residual resampling, unchanged from 0.2.0 apart from
  last-bit floating-point rounding (locked by a cross-platform regression
  test). Published unweighted results stay reproducible.
- `w` supplied: wild bootstrap, `y_boot_i = spl1(x_i) + r_i * v_i` with `v_i`
  a random ±1 sign. Each point keeps its own residual magnitude instead of
  drawing from a shared pool.

This changes `x0_std`, `x0_lo` and `x0_hi` for weighted runs, and can change
`x0` itself. The existing outlier guard and seeded reproducibility are
unchanged.

### Error columns must be finite and positive — breaking for bad input files

`reflection_method.io` now rejects error/weight values that are zero, negative,
`NaN` or infinite before constructing weights. Previously
`w = 1 / max(MAG_ERR, 1e-6)` silently clamped zero errors and let a single row
dominate the fit.

Error message format matches the existing CSV errors, e.g.
`Row 2, column 'MAG_ERR': error must be finite and positive, got 0`.

### Parsing moved to `reflection_method.io` — breaking for imports

All file parsing now lives in a new public module:

| Function | Signature / return |
| --- | --- |
| `parse_datetime_column(values)` | ISO timestamps → `(minutes_array, t0_utc)` |
| `parse_jd_column(values)` | JD strings → float array |
| `read_csv_file(path, x_col, y_col, w_col, time_format)` | `(x, y, w, t0_utc)` |
| `load_aavso(path, x_col="DATE-OBS", y_col="MAG", err_col="MAG_ERR")` | `(x, y, w, t0_utc, star_name, mag_err)` |

`parse_datetime_column` and `parse_jd_column` are no longer defined in
`reflection_method.cli`; `examples/plot_aavso.py` no longer defines
`load_aavso`. Import them from `reflection_method.io` instead.

The CLI's `read_csv_file` behaviour is otherwise unchanged: AAVSO comment
headers are supported, `MAG` is used on the logarithmic scale, and
`time_format` accepts only `iso` and `jd`.

### New plot-data API and extra return values — additive

- `reflection_method.prepare_plot_data(x, y, w, x0_opt, x0_grid, sigma2,
  pts_per_knot, degree, parabola_window)` returns a dict with `spl1`, `spl2`,
  `xr`, `spl_sigma`, `fit_window_lo`, `fit_window_hi` for `plot_all`.
- `find_minimum(..., return_scan=True)` also returns the main scan grid and
  its σ₂ values, so diagnostics no longer rerun the algorithm.

Return shapes:

| Flags | Return value |
| --- | --- |
| none | `result` |
| `return_samples=True` | `(result, x0_boot)` |
| `return_scan=True` | `(result, x0_grid, sigma2)` |
| both | `(result, x0_boot, x0_grid, sigma2)` |

The CLI uses both flags and a single `find_minimum` call; its diagnostic plot
now uses the reported `x0` directly. Any downstream code that patched or
wrapped the CLI's old second scan must be updated.

### Smaller behaviour changes

- `refine_x0_minimum`: the parabola fallback now returns the grid minimum when
  the fitted curve is flat (variation below `1e-12 * max(1, max|y_fit|)`).
  Previously a near-zero fitted curvature produced a noise-driven vertex far
  from the data minimum. Only nearly flat σ₂ curves are affected.
- `reflection_method.__init__`: `_PLOT_AVAILABLE` was removed. With matplotlib
  missing, `plot_original_spline`, `plot_scan` and `plot_all` are bound to
  `None` and excluded from `__all__`; they are no longer absent from the
  module namespace. Code reading `_PLOT_AVAILABLE` must check
  `reflection_method.plot_all is not None` instead.
- Docs fixed: CLI time formats in README/`docs/API.md` are `iso` and `jd`
  only; the `combine` docstring example is correct; `docs/TECHNICAL.md` now
  describes the implemented weighted objective and wild bootstrap.

### Tooling

- `.github/workflows/tests.yml` runs `pytest -q` on every push and pull request
  across Python 3.10, 3.11 and 3.12.
- `pyproject.toml` gained ruff, black and mypy configuration (not enforced by
  CI); `LICENSE` was added; plot outputs are ignored via `.gitignore`.

## Migration checklist for dependent projects

1. Replace result indexing/unpacking with attribute access; replace
   `result_to_dict` with `result.to_dict`.
2. If you import CLI parsing helpers, switch to `reflection_method.io`.
3. If you pass `w`, review reported `x0`, `sigma_min` and CI widths — the
   objective and bootstrap both changed. Scale invariance lets you keep the
   `1 / sigma` convention unchanged.
4. Validate your error columns: zero, negative and non-finite values now raise.
5. If you import plot functions at module load time, handle `None` when the
   `[plot]` extra is absent.
6. If you wrap `find_minimum` return values, account for the new `return_scan`
   flag and the four-element shape when both flags are set.
7. Review license compatibility before redistributing (GPL v3).
