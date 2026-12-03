# Windows Installation and Usage Guide

## 0. Install Python (if not already installed)

Python and pip are **not pre-installed** on Windows — you need to install them once:

1. Go to **[python.org/downloads/windows](https://www.python.org/downloads/windows/)**
2. Download the latest **Python 3.11+** (`.exe` file, ~25 MB)
3. Run the installer
4. ⚠️ **CRITICAL: Check "Add Python to PATH"** (bottom of the first installer screen)
5. Click "Install Now" → wait for completion
6. **Close and reopen your terminal** (PowerShell or cmd)

Verify:
```powershell
python --version
# Python 3.12.x

pip --version
# pip 24.x
```

> **Note:** If `python` doesn't work, try `py` (Windows Python Launcher).

---

## 1. Install reflection-method

### Method A: From PyPI (recommended, primary)

```powershell
# Core library only (numpy, scipy)
pip install reflection-method

# With plotting (matplotlib)
pip install "reflection-method[plot]"

# With CLI (click, pyyaml)
pip install "reflection-method[cli]"

# Everything (recommended)
pip install "reflection-method[plot,cli]"
```

> **Note:** If square brackets cause issues in PowerShell, install without them and add extras separately:
> ```powershell
> pip install reflection-method
> pip install matplotlib click pyyaml
> ```

---

### Method B: From GitHub (fallback — latest development version)

```powershell
# Everything at once
pip install "git+https://github.com/jochym/reflection-method.git[plot,cli]"

# Or without brackets:
pip install git+https://github.com/jochym/reflection-method.git
pip install matplotlib click pyyaml
```

Use this if you need a fix/feature not yet released on PyPI.

---

### Method C: From source (for development/contributing)

```powershell
git clone https://github.com/jochym/reflection-method.git
cd reflection-method
pip install -e ".[plot,cli]"
```

---

## 2. Verify Installation

```powershell
reflection-method --help
# or
python -c "import reflection_method; print(reflection_method.__version__)"
```

You should see the CLI help or version number (e.g., `0.3.1`).

---

## 3. CLI Usage — Example

Prepare an AAVSO-format data file (`.txt` with header `#NAME,DATE-OBS,MAG,MAG_ERR,...`).

```powershell
# Run on sample file (included in repo after cloning)
reflection-method tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt `
    -x DATE-OBS -y MAG -w MAG_ERR `
    -t iso -k 10 -d 3 -n 200 -b 60 -s 42 `
    -p v500_plot.png
```

**Parameter reference:**

| Parameter | Short | Default | Description |
|-----------|-------|---------|-------------|
| `--x-col` | `-x` | `DATE-OBS` | Time column name |
| `--y-col` | `-y` | `MAG` | Magnitude column name |
| `--w-col` | `-w` | (none) | Error/weight column name (e.g., `MAG_ERR`) |
| `--time-format` | `-t` | `iso` | Time format: `iso` (ISO date → UTC) or `jd` (Julian Date) |
| `--pts-per-knot` | `-k` | `10` | Points per spline knot |
| `--degree` | `-d` | `3` | Spline degree (1–5) |
| `--n-scan` | `-n` | `200` | Scan resolution for x₀ search |
| `--n-bootstrap` | `-b` | `60` | Bootstrap iterations |
| `--seed` | `-s` | (none) | Random seed for reproducibility |
| `--plot` | `-p` | (none) | Save 4-panel diagnostic plot to file |

**Output (YAML by default):**
```yaml
x0: 94.8619
x0_std: 0.1711
x0_lo: 94.7081
x0_hi: 95.0658
utc_time: '2026-08-08T22:14:03Z'
utc_uncertainty_s: 10.27
...
```

For scripting: `--format json`.

---

## 4. Python API Usage

```python
import numpy as np
from reflection_method import find_minimum

# x, y in any linear time units (JD, HJD, MJD, phase, minutes...)
x = np.array([...])  # time
y = np.array([...])  # magnitude (logarithmic scale)

# Eclipse = maximum of magnitude light curve → find_peak=True
result = find_minimum(x, y, pts_per_knot=10, degree=3, n_bootstrap=60, find_peak=True)

print(f"Minimum at x0 = {result.x0:.4f} ± {result.x0_std:.4f}")
print(f"68% CI: [{result.x0_lo:.4f}, {result.x0_hi:.4f}]")
```

**Result (`MinimumResult`):**
- `x0` — minimum epoch (same units as input `x`)
- `x0_std` — bootstrap standard error
- `x0_lo`, `x0_hi` — 68% confidence interval bounds
- `sigma_min` — minimum σ₂
- `n_points`, `n_bootstrap` — data points and bootstrap iterations used

---

## 5. Where to Find Test Files

After `git clone https://github.com/jochym/reflection-method.git`:

```
tests/fixtures/V456_Cyg_2461251_2026-07-29_G.aavso.txt
tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt

examples/quickstart.py          # minimal script
examples/plot_aavso.py          # full example with plots
examples/notebook/example.ipynb # Jupyter Notebook
```

Run the plotting example:
```powershell
pip install "reflection-method[plot]"
python examples/plot_aavso.py
# Plots saved to examples/plots/
```

---

## 6. Common Issues and Fixes

| Issue | Solution |
|-------|----------|
| `'pip' is not recognized` | Install Python with **"Add Python to PATH"** checked, or use `python -m pip ...` |
| Error with `[plot,cli]` in PowerShell | Install without brackets: `pip install reflection-method` then `pip install matplotlib click pyyaml` |
| `reflection-method` not found after install | **Close and reopen terminal** (refreshes PATH) |
| `ModuleNotFoundError: numpy` / `scipy` | `pip install numpy scipy` (pre-built wheels available for Windows) |
| UTF-8 / special characters in terminal | In PowerShell: `chcp 65001` |
| Compilation error (rare) | Install [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) — but numpy/scipy/matplotlib have wheels, so usually not needed |

---

## 7. System Requirements

- **Windows 10/11** (64-bit)
- **Python 3.10+** (3.11+ recommended)
- **RAM**: min. 2 GB (more for bootstrap with 60+ iterations on large datasets)
- **Disk space**: ~200–500 MB (numpy, scipy, matplotlib)

---

## 8. License

GPL-3.0-or-later — see [LICENSE](LICENSE).

---

## 9. Useful Links

- **Repository:** https://github.com/jochym/reflection-method
- **PyPI:** https://pypi.org/project/reflection-method/
- **Issues (bugs/questions):** https://github.com/jochym/reflection-method/issues
- **API Documentation:** [docs/API.md](docs/API.md)
- **Technical Details:** [docs/TECHNICAL.md](docs/TECHNICAL.md)