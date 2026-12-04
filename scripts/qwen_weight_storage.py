"""Measure native CPU weight placement for the registered Linux Qwen storage trial."""

import json
from collections import Counter
from pathlib import Path


def counters():
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "peak_rss_bytes": usage.ru_maxrss * 1024,
        "minor_faults": usage.ru_minflt,
        "major_faults": usage.ru_majflt,
    }


def mapping_class(model):
    mappings = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        (
            bounds,
            *_other,
        ) = line.split(None, 1)
        low, high = [int(value, 16) for value in bounds.split("-")]
        columns = line.split(maxsplit=5)
        path = columns[5] if len(columns) == 6 else ""
        mappings.append((low, high, path))
    totals, names = Counter(), Counter()
    for param in model.parameters():
        start = param.data_ptr()
        end = start + param.numel() * param.element_size()
        found = next((path for low, high, path in mappings if low <= start and end <= high), None)
        if found is None:
            raise ValueError("Active parameter crosses an undocumented virtual-memory mapping")
        kind = "file" if found.startswith("/") else "anonymous"
        totals[kind] += end - start
        names[kind] += 1
    result = {"bytes": dict(totals), "parameters": dict(names)}
    output = model.get_output_embeddings()
    if output is not None:
        result["input_output_alias"] = (
            model.get_input_embeddings().weight.data_ptr() == output.weight.data_ptr()
        )
    return result


def pread_model(snapshot):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, GenerationConfig, Qwen3ForCausalLM

    config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if config.model_type != "qwen3":
        raise ValueError("This experiment is restricted to Qwen3")
    generation = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    state = {}
    for name in sorted(set(weight_map.values())):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid shard filename")
        with safe_open(snapshot / name, framework="pt", device="cpu", backend="pread") as shard:
            tensor_names = shard.keys()
            if set(tensor_names) != {key for key in weight_map if weight_map[key] == name}:
                raise ValueError("Shard inventory differs from verified index")
            for key in tensor_names:
                tensor = shard.get_tensor(key)
                if tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16:
                    raise ValueError("Unexpected checkpoint tensor representation")
                state[key] = tensor
    model, info = Qwen3ForCausalLM.from_pretrained(
        None,
        config=config,
        generation_config=generation,
        state_dict=state,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "conversion_errors", "error_msgs")
    ):
        raise ValueError(f"Incomplete model loading: {info}")
    del state
    if model.generation_config.eos_token_id != generation.eos_token_id:
        raise ValueError("Lost the pinned generation configuration")
    return model.to("cpu").eval()


def replay_calibration(reader, frozen, report, progress=None):
    """Compare all eighty native training decisions and every source with the frozen receipts."""
    from scripts.corroboration_trial import REPORTS, fixture, load, validate_sources
    from scripts.verify_span_reference import verify_recorded_replay

    span_report = load(REPORTS / "admission-corroboration-span-replay.json")
    verify_recorded_replay(span_report)
    spans = {
        (item["case_id"], item["passage_id"]): item
        for item in span_report["splits"]["calibration"]["measurements"]
    }
    replay = {
        "cases_digest": frozen["cases_digest"],
        "threshold": frozen["threshold"],
        "measurements": [],
        "complete": False,
        "passed": False,
    }
    report["storage"]["calibration_replay"] = replay
    for case, expected in zip(fixture("calibration")["cases"], frozen["measurements"], strict=True):
        if expected["id"] != case["id"]:
            raise ValueError("Unexpected training case in frozen receipt")
        rows = []
        validate_sources(case["question"], [p["text"] for p in case["passages"]])
        for passage, ref in zip(case["passages"], expected["passages"], strict=True):
            if passage["id"] != ref["id"]:
                raise ValueError("Unexpected training passage in frozen receipt")
            before = counters()
            (row,) = reader.measure(case["question"], [passage["text"]])
            margin, windows, truncated = row["span_margin"], row["windows"], row["truncated"]
            if row["qwen_score"] == 0:
                # The paired method abstained without consulting XLM-R. Also verify its
                # independently registered margin and windows, outside the development timer.
                extra = reader.xlm.score(case["question"], passage["text"])
                margin, windows, truncated = extra.margin, extra.windows, extra.truncated
            reference = spans[(case["id"], passage["id"])]
            exact = (
                row["score"] == ref["score"]
                and row["qwen_score"] == ref["qwen_score"]
                and margin == ref["span_margin"]
                and windows == reference["windows"]
                and not truncated
            )
            after = counters()
            rows.append(
                {
                    **row,
                    "id": passage["id"],
                    "verified_margin": margin,
                    "verified_windows": windows,
                    "exact": exact,
                    "major_faults": after["major_faults"] - before["major_faults"],
                    "minor_faults": after["minor_faults"] - before["minor_faults"],
                    "peak_rss_bytes": after["peak_rss_bytes"],
                }
            )
        score = max(row["score"] for row in rows)
        replay["measurements"].append(
            {
                "id": case["id"],
                "passages": rows,
                "score": score,
                "accepted": score >= frozen["threshold"],
                "exact": score == expected["score"] and all(row["exact"] for row in rows),
            }
        )
        if progress:
            progress(report)
    replay["complete"] = True
    replay["passed"] = len(replay["measurements"]) == 80 and all(
        row["exact"] for row in replay["measurements"]
    )
