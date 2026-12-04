"""Cheap Linux subprocess regressions for native trial output and signal diagnostics."""
import hashlib
import json
import signal
import sys

import pytest

from scripts.corroboration_trial import run_development_worker

pytestmark = pytest.mark.integration


@pytest.mark.skipif(sys.platform != "linux", reason="Per-worker wait4 statistics require Linux")
@pytest.mark.parametrize("exit_status", [0, 2])
def test_supervised_worker_preserves_completed_reports_and_normal_exit_codes(tmp_path, exit_status):
    output = tmp_path / "report.json"
    child = ["from pathlib import Path", "import sys", "Path(sys.argv[-1]).write_bytes(b'recorded result')",
             f"raise SystemExit({exit_status})"]
    assert run_development_worker([sys.executable, "-c", "\n".join(child)], output, None, "mapped") == exit_status
    assert output.read_bytes() == b"recorded result"


@pytest.mark.skipif(sys.platform != "linux", reason="Per-worker wait4 statistics require Linux")
@pytest.mark.parametrize("with_checkpoint", [False, True])
def test_signal_publishes_incomplete_receipt_with_exact_child_usage_and_last_checkpoint(tmp_path, with_checkpoint):
    output = tmp_path / "report.json"
    progress = tmp_path / "progress.json" if with_checkpoint else None
    if progress:
        progress.write_text(json.dumps({"complete": False, "development": []}))
    child = ["from pathlib import Path", "import os,signal,sys", "Path(sys.argv[-1]).write_bytes(b'partial output')",
             "os.kill(os.getpid(),signal.SIGKILL)"]
    assert run_development_worker([sys.executable, "-c", "\n".join(child)], output, progress, "pread") == 137
    receipt = json.loads(output.read_text())
    assert receipt["schema"] == "corroboration-interrupted-worker-v1" and receipt["complete"] is False
    assert receipt["signal_name"] == "SIGKILL" and receipt["signal_number"] == signal.SIGKILL
    assert receipt["child_returncode"] == -9 and receipt["exit_status"] == 137
    assert receipt["linux_wait4"]["peak_rss_bytes"] > 0
    assert receipt["linux_wait4"]["minor_faults"] > 0 and receipt["linux_wait4"]["major_faults"] >= 0
    assert "eligibility" not in receipt and "metrics" not in receipt
    if progress:
        assert receipt["last_checkpoint"] == {"path": str(progress), "stage": "before_first_model_measurement",
                                              "sha256": hashlib.sha256(progress.read_bytes()).hexdigest(),
                                              "development_cases": 0, "calibration_cases": 0}
    else:
        assert receipt["last_checkpoint"] is None


@pytest.mark.skipif(sys.platform != "linux", reason="Native Linux worker supervisor")
def test_worker_exception_discards_partial_report(tmp_path):
    output = tmp_path / "report.json"
    code = "import sys; from pathlib import Path; Path(sys.argv[-1]).write_text('{'); raise RuntimeError()"
    assert run_development_worker([sys.executable, "-c", code], output, None, "mapped") == 1
    assert not output.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Native Linux worker supervisor")
def test_worker_success_requires_a_completed_report(tmp_path):
    output = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="without a report"):
        run_development_worker([sys.executable, "-c", "pass"], output, None, "mapped")
    assert not output.exists()
