"""Offline XLM-R span/null scorer for the registered corroboration experiment."""
from dataclasses import dataclass
from hashlib import file_digest
from math import inf, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL_ID = "deepset/xlm-roberta-base-squad2"
REVISION = "a5fab9908c8d856e8c583fd41ba6d92444e46477"
SNAPSHOT_SHA256 = {
    "config.json": "ca7df357689e66661e1ca8011eeea04d9981114e8f4989e8b89f79b78f931bda",
    "model.safetensors": "b3b3953828b8bc7794dc785ab29fb35d1efc988531633dd7bcf871728f883dd1",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "7638f5bbbe86ef6d604ef28ad3647dc690d6d117c81c0d63e885416be8da1150",
    "tokenizer_config.json": "7a33226d4265e3989cc6341666af179d0cc710136f4059aae0dd8c0797cba556",
}
MAX_LENGTH = 256
STRIDE = 128
MAX_WINDOWS = 8
MAX_SPAN = 30


@dataclass(frozen=True)
class SpanScore:
    margin: float
    windows: int
    truncated: bool


def _passage_windows(token_ids, capacity):
    """Construct only the first eight windows of the frozen pair-tokenizer policy."""
    if capacity <= 0 or (len(token_ids) > capacity and capacity <= STRIDE):
        raise ValueError("Question leaves insufficient passage space for the fixed XLM-R stride")
    windows = []
    start = 0
    while start < len(token_ids):
        end = min(start + capacity, len(token_ids))
        windows.append(token_ids[start:end])
        if end == len(token_ids) or len(windows) == MAX_WINDOWS:
            return windows, end < len(token_ids)
        start = end - STRIDE
    return windows, False


def _span_margin(start_logits, end_logits, first, stop):
    """Within-window best legal span minus the start/end logits at the leading CLS."""
    if any(not isfinite(value) for values in (start_logits, end_logits) for value in values):
        raise ValueError("XLM-R returned non-finite logits")
    best = max(start_logits[i] + max(end_logits[i:min(i + MAX_SPAN, stop)]) for i in range(first, stop))
    return best - (start_logits[0] + end_logits[0])


class XlmSpanReader:
    """Own one verified CPU model. Set worker thread counts before constructing it."""

    def __init__(self, snapshot_dir):
        with TemporaryDirectory() as verified:
            for name, expected in SNAPSHOT_SHA256.items():
                path = (Path(snapshot_dir) / name).resolve(strict=True)
                with path.open("rb") as source:
                    if file_digest(source, "sha256").hexdigest() != expected:
                        raise ValueError(f"XLM-R snapshot hash mismatch for {name}")
                (Path(verified) / name).symlink_to(path)
            import torch
            from transformers import AutoTokenizer, XLMRobertaForQuestionAnswering

            # Isolate these exact inputs from optional tokenizer/adapter files in user caches.
            self.tokenizer = AutoTokenizer.from_pretrained(
                verified, local_files_only=True, trust_remote_code=False, use_fast=True,
            )
            self.model = XLMRobertaForQuestionAnswering.from_pretrained(
                verified, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            ).to("cpu").eval()
        if not self.tokenizer.is_fast:
            raise ValueError("The pinned XLM-R fast tokenizer is required")

    def score(self, question: str, passage: str) -> SpanScore:
        if len(question) > 2_000 or len(passage) > 200_000:
            raise ValueError("XLM-R question or passage exceeds the input character limit")
        if not passage.strip():
            return SpanScore(-inf, 0, False)
        tokenizer = self.tokenizer
        question_ids, passage_ids = tokenizer(
            [question, passage], add_special_tokens=False, truncation=False, verbose=False,
        )["input_ids"]
        # XLM-R's paired sequence template is <s> question </s></s> passage </s>.
        prefix = [tokenizer.cls_token_id, *question_ids, tokenizer.sep_token_id, tokenizer.sep_token_id]
        windows, truncated = _passage_windows(passage_ids, MAX_LENGTH - len(prefix) - 1)
        if not windows:
            return SpanScore(-inf, 0, False)
        import torch

        width = len(prefix) + len(windows[0]) + 1
        rows = [prefix + window + [tokenizer.sep_token_id] for window in windows]
        inputs = torch.tensor([row + [tokenizer.pad_token_id] * (width - len(row)) for row in rows])
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
        with torch.inference_mode():
            logits = self.model(input_ids=inputs, attention_mask=mask)
        best = max(
            _span_margin(start, end, len(prefix), len(prefix) + len(window))
            for start, end, window in zip(logits.start_logits.tolist(), logits.end_logits.tolist(), windows, strict=True)
        )
        return SpanScore(best, len(windows), truncated)
