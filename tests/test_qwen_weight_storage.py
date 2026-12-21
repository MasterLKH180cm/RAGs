"""Small CPU-only controls for the optional resident weight experiment."""
import json
import sys

import pytest

from scripts.qwen_weight_storage import mapping_class, pread_model


@pytest.mark.integration
@pytest.mark.external
@pytest.mark.skipif(sys.platform != "linux", reason="The weight storage measurement uses Linux /proc/self/maps")
@pytest.mark.parametrize("tied", [True, False])
def test_tiny_cpu_pread_reproduces_native_weights_logits_mapping_and_generation_ids(tmp_path, tied):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from safetensors.torch import save_file
    from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(17)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=32,
                         tie_word_embeddings=True, eos_token_id=2, bos_token_id=1)
    config.save_pretrained(tmp_path)
    GenerationConfig(eos_token_id=[2, 3], bos_token_id=1, pad_token_id=0).save_pretrained(tmp_path)
    state = Qwen3ForCausalLM(config).to(torch.bfloat16).state_dict()
    head = state.pop("lm_head.weight").clone()
    if not tied:
        head[0, 0] += 1
    a, b = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file(dict(state), tmp_path / a)
    save_file({"lm_head.weight": head}, tmp_path / b)
    index = {"metadata": {"total_size": sum(t.numel() * t.element_size() for t in [*state.values(), head])},
             "weight_map": dict.fromkeys(state, a) | {"lm_head.weight": b}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    del state, head
    native = Qwen3ForCausalLM.from_pretrained(tmp_path, local_files_only=True, dtype=torch.bfloat16,
                                              attn_implementation="eager").eval()
    resident = pread_model(tmp_path)
    assert native.state_dict().keys() == resident.state_dict().keys()
    assert all(torch.equal(tensor, resident.state_dict()[k]) for k, tensor in native.state_dict().items())
    assert native.generation_config.eos_token_id == resident.generation_config.eos_token_id == [2, 3]
    mapped, owned = mapping_class(native), mapping_class(resident)
    assert mapped["input_output_alias"] is owned["input_output_alias"] is tied
    assert mapped["bytes"]["file"] > 0 and owned["bytes"].get("file", 0) == 0 and owned["bytes"]["anonymous"] > 0
    sample = torch.tensor([[1, 5, 7, 2]])
    with torch.inference_mode():
        assert torch.equal(native(sample).logits, resident(sample).logits)


@pytest.mark.unit
def test_research_reader_rejects_unknown_weight_storage_before_loading():
    from scripts.qwen_draft_reader import QwenDraftReader

    with pytest.raises(ValueError, match="Unknown Qwen weight storage"):
        QwenDraftReader("unused", qwen_storage="unregistered")


@pytest.mark.unit
@pytest.mark.parametrize("eligible", [True, False])
def test_resident_trial_replays_all_training_sources_only_after_development_passes(monkeypatch, eligible):
    import time
    from types import SimpleNamespace

    from scripts import corroboration_trial as trial
    from scripts import qwen_weight_storage as storage

    refs = {}
    for split in ("calibration", "development"):
        for case, ref in zip(trial.fixture(split)["cases"], trial.reference_rows(split), strict=True):
            for passage, recorded in zip(case["passages"], ref["passages"], strict=True):
                refs[case["question"], passage["text"]] = recorded

    class Reader:
        def __init__(self, cache, snapshot, *, qwen_storage):
            assert qwen_storage == "pread"
            self.qwen = SimpleNamespace(runtime=SimpleNamespace(model=None, identity={"artifacts": {}}), eos_ids={2, 3})
            self.xlm = SimpleNamespace(model=None, score=lambda q, p: SimpleNamespace(
                margin=refs[q, p]["span_margin"], windows=1, truncated=False))
        def measure(self, question, passages):
            rows = []
            for text in passages:
                ref = refs[question, text]
                q = ref["qwen_score"]
                rows.append({"qwen_score": q, "span_margin": ref["span_margin"] if q else None, "score": ref["score"],
                             "windows": 1 if q else 0, "truncated": False, "elapsed_seconds": 0.000001})
            return rows

    monkeypatch.setattr(trial, "PairedReader", Reader)
    monkeypatch.setattr(storage, "mapping_class", lambda _: {"bytes": {"anonymous": 42}, "parameters": {"anonymous": 1}})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(get_num_threads=lambda: 2, get_num_interop_threads=lambda: 2))
    started = time.monotonic_ns() - (1 if eligible else 200) * 10**9
    result = trial.native_run("fake", "fake", trial.calibrate()["threshold"], started, qwen_storage="pread")
    assert len(result["development"]) == 24 and result["complete"]
    assert all("major_faults" in p and "minor_faults" in p for row in result["development"] for p in row["passages"])
    recorded = result["storage"]
    assert recorded["development_eligible"] is eligible and recorded["passed"] is eligible
    if eligible:
        replay = recorded["calibration_replay"]
        assert replay["complete"] and replay["passed"] and len(replay["measurements"]) == 80
        assert all(p["verified_windows"] == 1 and p["exact"] for c in replay["measurements"] for p in c["passages"])
    else:
        assert recorded["calibration_replay"] is None
