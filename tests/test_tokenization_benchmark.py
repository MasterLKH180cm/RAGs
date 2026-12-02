"""The benchmark must compare real plans and publish bounded, reproducible data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import benchmark_tokenization as benchmark


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_benchmark_cli_records_actual_samples_work_and_exact_plan_parity(tmp_path):
    # HEAD exists in shallow CI checkouts too. This fixture verifies the report
    # contract; the separate performance run uses the immutable pre-change SHA.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report_path = tmp_path / "report.json"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/benchmark_tokenization.py"), "--baseline-ref", commit,
         "--quick", "--iterations", "2", "--warmup", "0", "--backends", "unicode", "utf8_bytes",
         "--report", str(report_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(report_path.read_text())
    assert json.loads(completed.stdout) == report
    assert report["passed"] and report["baseline_commit"] == commit
    assert report["method"]["quick_fixture"] and report["method"]["alternating_pair_order"]
    assert all(len(value) == 64 for value in report["source_hashes"].values())
    assert [case["backend"] for case in report["cases"]] == ["unicode", "utf8_bytes"]
    for case in report["cases"]:
        assert case["output_parity"] and case["chunks"] > 1
        assert len(case["plan_sha256"]) == 64
        assert case["source_characters"] < case["source_utf8_bytes"]
        assert case["median_wall_speedup"] > 0 and case["validation_character_reduction"] > 0
        for name in ("baseline", "optimized"):
            measured = case[name]
            assert measured["peak_python_allocated_bytes"] > 0
            assert measured["validation_work"]["validated_characters"] >= case["source_characters"]
            assert measured["validation_work"]["plan_sha256"] == case["plan_sha256"]
            for clock in ("wall_ms", "cpu_ms"):
                metric = measured[clock]
                assert metric["samples"] == len(metric["raw_ms"]) == 2
                assert 0 < metric["min_ms"] <= metric["median_ms"] <= metric["p95_ms"] <= metric["max_ms"]


@pytest.mark.unit
@pytest.mark.parametrize("commit", ["HEAD", "main", "--help", "a" * 39, "g" * 40, "a" * 41, None])
def test_baseline_requires_immutable_commit_before_git_execution(commit, monkeypatch):
    monkeypatch.setattr(benchmark.subprocess, "check_output", lambda *_a, **_k: pytest.fail("Invalid ref reached git"))
    with pytest.raises(ValueError, match="immutable"):
        benchmark.load_baseline(commit)


@pytest.mark.unit
@pytest.mark.parametrize("overrides", [
    {"iterations": 0}, {"iterations": 31}, {"iterations": True},
    {"warmup": -1}, {"warmup": 11}, {"warmup": False},
    {"backends": []}, {"backends": ["unicode", "unicode"]}, {"backends": ["unknown"]},
])
def test_invalid_workload_is_rejected_before_loading_source(overrides, monkeypatch):
    args = argparse.Namespace(baseline_ref=benchmark.BASELINE, iterations=1, warmup=0,
                              backends=["unicode"], quick=True)
    for name, value in overrides.items():
        setattr(args, name, value)
    monkeypatch.setattr(benchmark, "load_baseline", lambda *_: pytest.fail("Invalid workload loaded baseline"))
    with pytest.raises(ValueError, match="iterations"):
        benchmark.run(args)


@pytest.mark.unit
def test_missing_baseline_is_a_failure_instead_of_silent_comparison_to_current(monkeypatch):
    def missing(*_args, **_kwargs):
        raise subprocess.CalledProcessError(128, ["git", "show"])

    monkeypatch.setattr(benchmark.subprocess, "check_output", missing)
    with pytest.raises(ValueError, match="fetch the requested commit"):
        benchmark.load_baseline(benchmark.BASELINE)
