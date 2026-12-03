"""Input helpers for AAVSO-style photometry files.

The core algorithm is I/O-free; all file parsing lives here. Weights follow
the convention ``w = 1 / sigma``.
"""


import numpy as np


def parse_datetime_column(values: list[str]) -> tuple[np.ndarray, np.datetime64]:
    """Parse ISO datetime strings to minutes elapsed from the first timestamp.

    Accepts ISO-8601 timestamps with either a space or ``T`` separator
    (e.g. AAVSO ``DATE-OBS`` values like ``2026-08-08 20:43:16.427``).
    Timestamps are treated as naive UTC, following the AAVSO convention.

    Parameters
    ----------
    values : list[str]
        ISO datetime strings to parse.

    Returns
    -------
    tuple[np.ndarray, np.datetime64]
        ``(x_minutes, t0_utc)`` where ``x_minutes`` is the time of each point
        in minutes relative to the earliest timestamp, and ``t0_utc`` is that
        earliest timestamp as ``datetime64[ms]`` (UTC).

    Raises
    ------
    ValueError
        If any value cannot be parsed as an ISO datetime.
    """
    import datetime

    timestamps = []
    for v in values:
        try:
            v_clean = v.strip().replace(" ", "T")
            dt = datetime.datetime.fromisoformat(v_clean)
            timestamps.append(dt)
        except (ValueError, TypeError):
            raise ValueError(f"Cannot parse datetime: {v}")

    ts = np.array([np.datetime64(dt, "ms") for dt in timestamps])
    t0 = ts.min()
    x_minutes = ((ts - t0) / np.timedelta64(1, "m")).astype(float)
    return x_minutes, t0


def parse_jd_column(values: list[str]) -> np.ndarray:
    """Parse a Julian Date column to floats."""
    return np.array([float(v) for v in values], dtype=float)


def _weights_from_errors(err: np.ndarray, col: str) -> np.ndarray:
    """Build weights under the ``w = 1 / sigma`` convention.

    Non-finite or non-positive errors are rejected with row context; silently
    clamping them would let a single bad row dominate the fit.
    """
    for i, value in enumerate(err):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"Row {i+1}, column '{col}': error must be finite and positive, "
                f"got {value}"
            )
    return 1.0 / err


def _read_rows(
    path: str,
    required_cols: list[str],
) -> tuple[list[str], list[dict[str, str]]]:
    """Find the header and data rows of an AAVSO-style CSV file.

    The header is normally in a comment line like
    ``#NAME,DATE-OBS,MAG,MAG_ERR,...``; the first non-comment line is used as
    a fallback.

    Raises
    ------
    ValueError
        If no header or no data rows are found, or a requested column is
        missing.
    """
    import csv

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    header_line = None
    data_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#") and "," in stripped and "=" not in stripped[1:]:
            header_line = stripped[1:].strip()
            data_start = i + 1
            break

    if header_line is None:
        for i, line in enumerate(lines):
            if line.strip() and not line.strip().startswith("#"):
                header_line = line.strip()
                data_start = i + 1
                break

    if header_line is None:
        raise ValueError("No header found in file")

    fieldnames = [c.strip() for c in header_line.split(",")]

    data_lines = [
        line for line in lines[data_start:]
        if line.strip() and not line.strip().startswith("#")
    ]
    if not data_lines:
        raise ValueError("No data rows found")

    rows = list(csv.DictReader(data_lines, fieldnames=fieldnames))
    if not rows:
        raise ValueError("No data rows found")

    for col in required_cols:
        if col not in fieldnames:
            raise ValueError(f"Column '{col}' not found. Available: {fieldnames}")

    return fieldnames, rows


def _float_column(rows: list[dict[str, str]], col: str) -> np.ndarray:
    """Convert a column to floats, reporting the row and column on failure."""
    values = []
    for i, row in enumerate(rows):
        try:
            values.append(float(row[col]))
        except (ValueError, TypeError):
            raise ValueError(
                f"Row {i+1}, column '{col}': cannot convert '{row[col]}' to float"
            )
    return np.array(values)


def read_csv_file(
    path: str,
    x_col: str,
    y_col: str,
    w_col: str | None,
    time_format: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.datetime64 | None]:
    """Read a CSV file and extract ``x``, ``y`` and optional weights.

    Handles AAVSO-style extended format where the column header is in a
    comment line like ``#NAME,DATE-OBS,MAG,MAG_ERR,...``. The ordinate column
    (typically ``MAG``) is used as-is, on the logarithmic magnitude scale:
    for an eclipsing binary the eclipse minimum is therefore a *maximum* of
    ``y``, so the caller should use ``find_peak=True``.

    Parameters
    ----------
    path : str
        Path to the CSV file.
    x_col, y_col : str
        Names of the time and ordinate columns.
    w_col : str or None
        Name of the measurement-error column, or None.
    time_format : str
        ``"iso"`` (DATE-OBS to minutes and UTC) or ``"jd"``. Heliocentric
        and barycentric corrections are out of scope.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray or None, np.datetime64 or None]
        ``(x, y, w, t0_utc)``. For ``"iso"``, ``x`` is minutes from the first
        timestamp and ``t0_utc`` is that timestamp; for ``"jd"``, ``x`` is the
        Julian Date and ``t0_utc`` is None.
    """
    _, rows = _read_rows(path, [x_col, y_col] + ([w_col] if w_col else []))
    y = _float_column(rows, y_col)
    w = _weights_from_errors(_float_column(rows, w_col), w_col) if w_col else None

    x_raw = [row[x_col] for row in rows]
    t0_utc = None
    if time_format == "iso":
        x, t0_utc = parse_datetime_column(x_raw)
    elif time_format == "jd":
        x = parse_jd_column(x_raw)
    else:
        raise ValueError(f"Unknown time_format: {time_format}")

    return x, y, w, t0_utc


def load_aavso(
    path: str,
    x_col: str = "DATE-OBS",
    y_col: str = "MAG",
    err_col: str = "MAG_ERR",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.datetime64, str, np.ndarray]:
    """Read an AAVSO extended-format file into arrays.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.datetime64, str, np.ndarray]
        ``(x_minutes, y_mag, w, t0_utc, star_name, mag_err)`` where ``x`` is
        the time in minutes from the first observation, ``y`` the magnitude
        as reported (logarithmic scale), ``w`` the weights ``1 / MAG_ERR``,
        ``t0_utc`` the first timestamp, ``star_name`` the value of the
        ``NAME`` column and ``mag_err`` the photometric error of each point
        in magnitudes (the ``MAG_ERR`` column as-is).
    """
    _, rows = _read_rows(path, [x_col, y_col, err_col])

    star_name = rows[0]["NAME"]
    x, t0 = parse_datetime_column([row[x_col] for row in rows])
    y = _float_column(rows, y_col)
    err = _float_column(rows, err_col)
    w = _weights_from_errors(err, err_col)

    return x, y, w, t0, star_name, err
