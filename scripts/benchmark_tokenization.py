"""Compare exact source-window plans with an immutable repository baseline.

Only warm, in-process chunk construction is timed. Tokenizer initialization,
embedding, database, network, and model inference are outside this measurement.
Fetch the requested baseline commit before running from a shallow checkout.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from time import perf_counter, process_time
import tracemalloc
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rags.chunking import ChunkConfig, chunk_document  # noqa: E402
import rags.tokenization as current  # noqa: E402


BASELINE = "5f90a7f80f6bc10065aa0c262a6eb95f1bdd23d8"
BACKENDS = ("unicode", "utf8_bytes", "tiktoken")
SOURCE = "租戶知識 e\u0301 🚀 alpha beta.\n"
SIZES = {"unicode": 160000, "utf8_bytes": 40000, "tiktoken": 80000}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_baseline(commit: str) -> tuple[ModuleType, str]:
    if not isinstance(commit, str) or re.fullmatch(r"[a-fA-F0-9]{40}", commit) is None:
        raise ValueError("Baseline must be an immutable 40-character Git commit SHA")
    try:
        source = subprocess.check_output(
            ["git", "show", commit + ":rags/tokenization.py"], cwd=ROOT,
            stderr=subprocess.PIPE, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Baseline source unavailable; fetch the requested commit before benchmarking") from exc
    if len(source) > 1024 * 1024:
        raise ValueError("Baseline tokenizer source exceeds its bounded size")
    name = "_rags_tokenization_baseline_" + commit.lower()
    module = ModuleType(name)
    sys.modules[name] = module  # dataclass resolves the defining module.
    try:
        exec(compile(source, commit + ":rags/tokenization.py", "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module, hashlib.sha256(source).hexdigest()


def signature(plan) -> str:
    return hashlib.sha256(json.dumps(asdict(plan), sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def summary(samples: list[float]) -> dict:
    ordered = sorted(samples)
    position = (len(ordered) - 1) * 0.95
    lower, upper = math.floor(position), math.ceil(position)
    return {"samples": len(samples), "median_ms": statistics.median(samples),
            "p95_ms": ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower),
            "min_ms": min(samples), "max_ms": max(samples), "raw_ms": samples}


def validation_work(module, action) -> dict:
    original = module._text
    calls, characters = 0, 0

    def counted(value):
        nonlocal calls, characters
        calls += 1
        characters += len(value)
        return original(value)

    module._text = counted
    try:
        digest = signature(action())
    finally:
        module._text = original
    return {"validation_calls": calls, "validated_characters": characters, "plan_sha256": digest}


def peak_allocation(action) -> tuple[int, str]:
    if tracemalloc.is_tracing():
        raise ValueError("Run benchmark without an existing tracemalloc session")
    gc.collect()
    tracemalloc.start()
    try:
        plan = action()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak, signature(plan)


def benchmark_case(baseline, backend: str, iterations: int, warmup: int, *, quick: bool) -> dict:
    config = {"backend": backend}
    if backend == "tiktoken":
        config["encoding"] = "cl100k_base"
    tokenizers = {"baseline": baseline.resolve_tokenizer(config), "optimized": current.resolve_tokenizer(config)}
    size = SIZES[backend] // (10 if quick else 1)
    source = (SOURCE * ((size + len(SOURCE) - 1) // len(SOURCE)))[:size]
    chunking = ChunkConfig(strategy="fixed", max_tokens=256, overlap_tokens=32)
    actions = {name: (lambda tokenizer=tokenizer: chunk_document(
        source, title="Synthetic token-window benchmark", tokenizer=tokenizer, config=chunking,
    )) for name, tokenizer in tokenizers.items()}
    expected = actions["baseline"]()
    digest = signature(expected)
    require(signature(actions["optimized"]()) == digest, "Full chunk plan differs from baseline")
    chunk_count = len(expected.chunks)
    del expected
    for _ in range(warmup):
        for action in actions.values():
            require(signature(action()) == digest, "Warmup changed the chunk plan")
    measurements = {name: {"wall": [], "cpu": []} for name in actions}
    for iteration in range(iterations):
        order = ("baseline", "optimized") if iteration % 2 == 0 else ("optimized", "baseline")
        for name in order:
            gc.collect()
            cpu_started, started = process_time(), perf_counter()
            plan = actions[name]()
            elapsed, cpu_elapsed = perf_counter() - started, process_time() - cpu_started
            measurements[name]["wall"].append(elapsed * 1000)
            measurements[name]["cpu"].append(cpu_elapsed * 1000)
            require(signature(plan) == digest, "Measured chunk plan differs from baseline")
            del plan
    result = {
        "backend": backend, "tokenizer_profile": tokenizers["optimized"].profile,
        "source_characters": len(source), "source_utf8_bytes": len(source.encode("utf-8")),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "chunk_config": asdict(chunking), "chunks": chunk_count, "plan_sha256": digest,
        "output_parity": True,
    }
    for name, module in (("baseline", baseline), ("optimized", current)):
        work = validation_work(module, actions[name])
        peak, peak_digest = peak_allocation(actions[name])
        require(work["plan_sha256"] == peak_digest == digest, "Instrumentation changed the chunk plan")
        result[name] = {"wall_ms": summary(measurements[name]["wall"]),
                        "cpu_ms": summary(measurements[name]["cpu"]),
                        "validation_work": work, "peak_python_allocated_bytes": peak}
    result["median_wall_speedup"] = result["baseline"]["wall_ms"]["median_ms"] / result["optimized"]["wall_ms"]["median_ms"]
    result["validation_character_reduction"] = (
        result["baseline"]["validation_work"]["validated_characters"]
        / result["optimized"]["validation_work"]["validated_characters"]
    )
    return result


def run(args) -> dict:
    if (type(args.iterations) is not int or not 1 <= args.iterations <= 30
            or type(args.warmup) is not int or not 0 <= args.warmup <= 10
            or not args.backends or len(set(args.backends)) != len(args.backends)
            or not set(args.backends) <= set(BACKENDS)):
        raise ValueError("Use 1..30 iterations, 0..10 warmups and unique supported backends")
    baseline, baseline_hash = load_baseline(args.baseline_ref)
    return {
        "schema_version": "token-window-optimization-v1", "passed": True,
        "measured_at": datetime.now(UTC).isoformat(), "baseline_commit": args.baseline_ref,
        "source_hashes": {"baseline_tokenization_sha256": baseline_hash,
                          "optimized_tokenization_sha256": hashlib.sha256((ROOT / "rags/tokenization.py").read_bytes()).hexdigest(),
                          "shared_chunking_sha256": hashlib.sha256((ROOT / "rags/chunking.py").read_bytes()).hexdigest(),
                          "benchmark_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "scope": "warm in-process chunk_document with baseline or optimized tokenizer; same chunking implementation",
        "limitations": ["synthetic input, concurrency 1", "no cold-start or tokenizer-initialization comparison",
                        "no embedding, database, network or model-inference throughput claim",
                        "tracemalloc measures Python allocations, not total RSS or all native-library allocations",
                        "small sample sizes describe this run, not a production latency SLO"],
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "machine": platform.machine(), "cpu_count": os.cpu_count(),
                        "affinity_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "method": {"iterations": args.iterations, "warmup_per_version": args.warmup,
                   "unmeasured_parity_passes_per_version": 1,
                   "alternating_pair_order": True, "percentile_method": "linear_interpolation",
                   "timing_instrumentation": "perf_counter and process_time; correctness hashing outside timed region",
                   "work_and_memory_instrumentation": "separate untimed executions", "quick_fixture": args.quick},
        "cases": [benchmark_case(baseline, name, args.iterations, args.warmup, quick=args.quick)
                  for name in args.backends],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--quick", action="store_true", help="Small correctness fixture, not the full performance workload")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = run(args)
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
