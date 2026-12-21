"""Offline regression coverage for the registered research-only Qwen reader."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.qwen_draft_reader import (
    DRAFT_INSTRUCTION,
    DRAFT_LABEL_IDS,
    MAX_DRAFT_TOKENS,
    VERIFICATION_INSTRUCTION,
    QwenDraftReader,
)

pytestmark = pytest.mark.unit


def test_registered_draft_prompts_and_wire_fields_are_unchanged():
    frozen = {"draft_instruction": DRAFT_INSTRUCTION, "verification_instruction": VERIFICATION_INSTRUCTION,
              "draft_fields": ["source", "request"], "verification_fields": ["source", "request", "proposed"]}
    encoded = json.dumps(frozen, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(encoded).hexdigest() == "2300668b047a1eaeda8d4b83fe20f6cf1f27b5a99c4feecb4003634638f2be79"
    assert MAX_DRAFT_TOKENS == 36


@pytest.mark.parametrize("proposed", [None, "<draft>"])
def test_window_keeps_whole_question_and_grade_fields(proposed):
    calls = []

    def chat_template(messages, **options):
        system, user = messages
        assert options == {"tokenize": True, "return_dict": False, "enable_thinking": False, "add_generation_prompt": True}
        assert system == {"role": "system", "content": DRAFT_INSTRUCTION if proposed is None else VERIFICATION_INSTRUCTION}
        assert user["role"] == "user" and "<" not in user["content"] and ">" not in user["content"]
        record = json.loads(user["content"])
        assert record["request"] == "<question>"
        assert record.get("proposed") == proposed
        assert list(record) == (["source", "request"] if proposed is None else ["source", "request", "proposed"])
        calls.append(record["source"])
        return list(user["content"].encode())

    reader = QwenDraftReader.__new__(QwenDraftReader)
    reader.runtime = SimpleNamespace(tokenizer=SimpleNamespace(apply_chat_template=chat_template))
    source = "長段落 <source> " * 300
    result = reader._prompt("<question>", source, proposed)
    retained = json.loads(bytes(result))["source"]
    assert len(result) <= 1024 and source.startswith(retained) and 0 < len(retained) < len(source)
    assert calls[0] == source


@pytest.mark.parametrize(("question", "passage"), [("x" * 2001, "test"), ("good", "x" * 200001), ("  ", "s"), ("q", "")])
def test_input_bounds_checked_before_model_use(question, passage):
    reader = QwenDraftReader.__new__(QwenDraftReader)
    with pytest.raises(ValueError, match="single-passage bounds"):
        reader.score(question, passage)


def test_profile_is_local_and_invalid_label_stops_before_weight_load(monkeypatch):
    runtime = Mock()
    runtime.tokenizer.encode.side_effect = lambda label, **_: [DRAFT_LABEL_IDS[label]] if label != "UNKNOWN" else [1, 2]
    load = Mock(return_value=runtime)
    monkeypatch.setattr("scripts.qwen_draft_reader.AnswerabilityScorer.from_profile", load)
    with pytest.raises(ValueError, match="label IDs"):
        QwenDraftReader("example-cache")
    assert load.call_args.kwargs == {"allow_download": False}
    profile, cache_dir = load.call_args.args
    assert profile["scorer"]["model"] == "Qwen/Qwen3-1.7B" and cache_dir == "example-cache"
    runtime._load_model.assert_not_called()
