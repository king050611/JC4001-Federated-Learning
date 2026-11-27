import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from src.utils.config import PROJECT_ROOT


@pytest.fixture
def cli_temp_dir():
    # The CLI appends a run ID and filenames. Use a short parent on Windows.
    parent = PROJECT_ROOT / ".pytest_cache"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cli-", dir=parent) as path:
        yield Path(path)


def _run(*args):
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), *map(str, args)],
        cwd=Path(PROJECT_ROOT).parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )


def test_default_entry_point_creates_run_files(cli_temp_dir):
    result = _run("--data-root", cli_temp_dir / "data", "--output-root", cli_temp_dir / "results")
    assert result.returncode == 0, result.stderr
    (run_dir,) = (cli_temp_dir / "results" / "development").iterdir()
    details = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert details["torch"]
    assert metadata["status"] == "passed"
    assert (run_dir / "config.yaml").is_file()
    assert "Environment check PASS" in (run_dir / "run.log").read_text(encoding="utf-8")


def test_future_mode_reports_todo():
    result = _run("--mode", "federated")
    assert result.returncode == 2
    assert "TODO" in result.stderr


def test_real_mnist_smoke(cli_temp_dir):
    raw = PROJECT_ROOT / "data" / "raw" / "MNIST" / "raw"
    files = (
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    )
    if not all((raw / filename).is_file() for filename in files):
        pytest.skip("Real MNIST cache unavailable. Run the CLI smoke test with downloading enabled.")
    result = _run("--mode", "smoke-test", "--device", "cpu", "--no-download",
                  "--output-root", cli_temp_dir)
    assert result.returncode == 0, result.stderr
    (run_dir,) = (cli_temp_dir / "development").iterdir()
    details = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
    assert [details["data"][split]["samples"] for split in ("train", "validation", "test")] == [
        54_000, 6_000, 10_000
    ]
    assert details["model"]["output_shape"] == [64, 10]
    assert (run_dir / "smoke_checkpoint.pt").is_file()
