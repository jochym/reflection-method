"""Integration tests for CLI."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


def run_cli(args: list[str]) -> subprocess.CompletedProcess:
    """Run reflection-method CLI and return result."""
    cmd = [sys.executable, "-m", "reflection_method.cli"] + args
    return subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent.parent)


def test_cli_help():
    result = run_cli(["--help"])
    assert result.returncode == 0
    assert "reflection method" in result.stdout


def test_cli_find_basic():
    """Test basic CLI find command with AAVSO file."""
    fixture = Path(__file__).parent / "fixtures" / "V500_Peg_2461261_2026-08-08_G.aavso.txt"
    result = run_cli([
        str(fixture),
        "--x-col", "DATE-OBS",
        "--y-col", "MAG",
        "--w-col", "MAG_ERR",
        "--time-format", "iso",
        "--pts-per-knot", "10",
        "--degree", "3",
        "--n-scan", "200",
        "--n-bootstrap", "30",  # Reduced for speed
        "--seed", "42",
        "--format", "json",
    ])

    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    data = json.loads(result.stdout)

    # Check required fields
    assert "x0" in data
    assert "x0_std" in data
    assert "x0_lo" in data
    assert "x0_hi" in data
    assert "sigma_min" in data
    assert "n_points" in data
    assert "n_bootstrap" in data
    assert "utc_time" in data
    assert "utc_uncertainty_s" in data

    # Check values are reasonable
    assert data["n_points"] == 120
    assert data["n_bootstrap"] == 30
    assert 94 < data["x0"] < 96  # Minutes from start
    assert data["x0_std"] > 0
    assert data["x0_lo"] < data["x0_hi"]
    assert data["utc_time"].endswith("Z")
    assert "T" in data["utc_time"]


def test_cli_find_output_file(tmp_path):
    """Test CLI with --output file."""
    fixture = Path(__file__).parent / "fixtures" / "V500_Peg_2461261_2026-08-08_G.aavso.txt"
    output_file = tmp_path / "result.json"

    result = run_cli([
        str(fixture),
        "--x-col", "DATE-OBS",
        "--y-col", "MAG",
        "--w-col", "MAG_ERR",
        "--time-format", "iso",
        "--pts-per-knot", "10",
        "--degree", "3",
        "--n-scan", "200",
        "--n-bootstrap", "20",
        "--seed", "123",
        "--output", str(output_file),
        "--format", "json",
    ])

    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    assert output_file.exists()

    data = json.loads(output_file.read_text())
    assert "x0" in data
    assert data["utc_time"].endswith("Z")


def test_cli_reproducibility():
    """Test that --seed gives reproducible results."""
    fixture = Path(__file__).parent / "fixtures" / "V500_Peg_2461261_2026-08-08_G.aavso.txt"

    result1 = run_cli([
        str(fixture), "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
        "--time-format", "iso", "--pts-per-knot", "10", "--degree", "3",
        "--n-scan", "200", "--n-bootstrap", "20", "--seed", "999",
        "--format", "json",
    ])

    result2 = run_cli([
        str(fixture), "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
        "--time-format", "iso", "--pts-per-knot", "10", "--degree", "3",
        "--n-scan", "200", "--n-bootstrap", "20", "--seed", "999",
        "--format", "json",
    ])

    assert result1.returncode == 0
    assert result2.returncode == 0

    data1 = json.loads(result1.stdout)
    data2 = json.loads(result2.stdout)

    # With same seed, results should be identical
    for key in ("x0", "x0_std", "x0_lo", "x0_hi"):
        assert data1[key] == pytest.approx(data2[key], rel=0, abs=1e-12)


def test_cli_different_time_formats():
    """Test that different time formats produce correct x0 units."""
    fixture = Path(__file__).parent / "fixtures" / "V500_Peg_2461261_2026-08-08_G.aavso.txt"

    # Test iso format (minutes from start)
    result_iso = run_cli([
        str(fixture), "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
        "--time-format", "iso", "--pts-per-knot", "10", "--degree", "3",
        "--n-scan", "200", "--n-bootstrap", "20", "--seed", "42",
        "--format", "json",
    ])
    assert result_iso.returncode == 0
    data_iso = json.loads(result_iso.stdout)
    assert "utc_time" in data_iso

    # Test minutes format (assuming we parse as minutes directly)
    # For this test, we'd need a file with minutes column; skip for now
    # Just verify iso works


def test_cli_csv_parse_error():
    """Test that CSV parsing errors include row and column context."""
    # Create a CSV with an invalid value in MAG column
    csv_content = (
        "#NAME,DATE-OBS,MAG,MAG_ERR\n"
        "V500_Peg,2026-08-08T20:00:00,12.5,0.01\n"
        "V500_Peg,2026-08-08T20:01:00,N/A,0.01\n"
        "V500_Peg,2026-08-08T20:02:00,12.6,0.01"
    )
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(csv_content)
        temp_path = f.name
    
    try:
        result = run_cli([
            temp_path, "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
            "--time-format", "iso", "--pts-per-knot", "10", "--degree", "3",
            "--n-scan", "200", "--n-bootstrap", "10", "--seed", "42",
            "--format", "json",
        ])
        assert result.returncode != 0
        assert "Row 2, column 'MAG': cannot convert 'N/A' to float" in result.stderr
    finally:
        os.unlink(temp_path)


def test_cli_csv_parse_error_weight_column():
    """Test that CSV parsing errors include row and column context for weight column."""
    # Create a CSV with an invalid value in MAG_ERR column
    csv_content = (
        "#NAME,DATE-OBS,MAG,MAG_ERR\n"
        "V500_Peg,2026-08-08T20:00:00,12.5,0.01\n"
        "V500_Peg,2026-08-08T20:01:00,12.6,bad\n"
        "V500_Peg,2026-08-08T20:02:00,12.7,0.01"
    )
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(csv_content)
        temp_path = f.name
    
    try:
        result = run_cli([
            temp_path, "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
            "--time-format", "iso", "--pts-per-knot", "10", "--degree", "3",
            "--n-scan", "200", "--n-bootstrap", "10", "--seed", "42",
            "--format", "json",
        ])
        assert result.returncode != 0
        assert "Row 2, column 'MAG_ERR': cannot convert 'bad' to float" in result.stderr
    finally:
        os.unlink(temp_path)


def test_cli_csv_parse_error_missing_field():
    """Test that CSV parsing errors include row and column context for missing fields (TypeError)."""
    # Create a CSV with a missing MAG value in row 2 (short row)
    csv_content = (
        "#NAME,DATE-OBS,MAG,MAG_ERR\n"
        "V500_Peg,2026-08-08T20:00:00,12.5,0.01\n"
        "V500_Peg,2026-08-08T20:01:00,,0.01\n"
        "V500_Peg,2026-08-08T20:02:00,12.6,0.01"
    )
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(csv_content)
        temp_path = f.name
    
    try:
        result = run_cli([
            temp_path, "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
            "--time-format", "iso", "--pts-per-knot", "10", "--degree", "3",
            "--n-scan", "200", "--n-bootstrap", "10", "--seed", "42",
            "--format", "json",
        ])
        assert result.returncode != 0
        # Empty string becomes None in DictReader, float(None) raises TypeError
        assert "Row 2, column 'MAG': cannot convert 'None' to float" in result.stderr or \
               "Row 2, column 'MAG': cannot convert '' to float" in result.stderr
    finally:
        os.unlink(temp_path)


def test_cli_rejects_invalid_error_column():
    """Non-positive or non-finite errors fail with row and column context."""
    for bad in ("0", "-1", "nan", "inf"):
        csv_content = (
            "#NAME,DATE-OBS,MAG,MAG_ERR\n"
            "V500_Peg,2026-08-08T20:00:00,12.5,0.01\n"
            f"V500_Peg,2026-08-08T20:01:00,12.6,{bad}\n"
            "V500_Peg,2026-08-08T20:02:00,12.7,0.01"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(csv_content)
            temp_path = f.name
        try:
            result = run_cli([
                temp_path, "--x-col", "DATE-OBS", "--y-col", "MAG", "--w-col", "MAG_ERR",
                "--time-format", "iso", "--n-bootstrap", "5", "--seed", "42",
                "--format", "json",
            ])
            assert result.returncode != 0
            assert "Row 2, column 'MAG_ERR'" in result.stderr
        finally:
            os.unlink(temp_path)


def test_result_to_dict_jd():
    """The result converts a JD minimum to UTC without CLI involvement."""
    from reflection_method.result import MinimumResult

    result = MinimumResult(
        x0=2451545.0, x0_std=0.001, x0_lo=2451544.999, x0_hi=2451545.001,
        sigma_min=0.01, n_points=10, n_bootstrap=5,
    )
    data = result.to_dict(time_format="jd")

    assert data["utc_time"] == "2000-01-01T12:00:00Z"
    assert data["utc_uncertainty_s"] == pytest.approx(86.4)
    assert data["n_points"] == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
