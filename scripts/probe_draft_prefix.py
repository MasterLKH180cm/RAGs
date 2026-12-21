"""Compare cached public draft/verification prefixes against full-prompt Qwen on four fixed probes."""

import argparse
import hashlib
import json
import math
import resource
import sys
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from rags.admission_eval import write_new
from rags.answerability import QWEN_LIMITS
from scripts.qwen_draft_reader import (
    ABSTAIN,
    ABSTAIN_PREFIX,
    DRAFT_INSTRUCTION,
    DRAFT_LABEL_IDS,
    MAX_DRAFT_TOKENS,
    VERIFICATION_INSTRUCTION,
    QwenDraftReader,
)

# Written independently of research calibration/development and of any holdout, before any probe run.
PROBES = [
    ("new-en-short", "Which fastener holds the violet lid?", "A brass rivet holds the violet lid."),
    ("new-zh-short", "誰負責整理銀色活頁夾？", "銀色活頁夾由小岑整理，紅色活頁夾由小吳整理。"),
    (
        "new-en-unknown",
        "Which color is the Amber Station wall?",
        "Amber Station is open for guided tours on Fridays.",
    ),
    (
        "new-en-detail",
        "What are the workshop's date and venue, who will host it, and when do doors open?",
        "Moss & Glass hosts the workshop on 18 November 2032 at Bay Atrium. Doors open at 08:25 local time.",
    ),
]


class PrefixPrototype(QwenDraftReader):
    """Use the exact original checkpoint. Only immutable public system instructions are ever retained."""

    def __init__(self, baseline):
        self.runtime = baseline.runtime
        self.eos_ids = baseline.eos_ids
        self.prefixes = {}
        torch = self.runtime.torch
        with torch.inference_mode():
            for public in (DRAFT_INSTRUCTION, VERIFICATION_INSTRUCTION):
                tokens = self.runtime.tokenizer.apply_chat_template(
                    [{"role": "system", "content": public}],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                inputs = torch.tensor([tokens], dtype=torch.long, device="cpu")
                state = self.runtime.model(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=True, logits_to_keep=1
                )
                self.prefixes[public] = (tokens, state.past_key_values)

    def _first(self, full, public):
        tokens, cache = self.prefixes[public]
        if full[: len(tokens)] != tokens or len(full) == len(tokens):
            raise ValueError("Full prompt does not start with the immutable public message")
        torch = self.runtime.torch
        suffix = torch.tensor([full[len(tokens) :]], dtype=torch.long, device="cpu")
        mask = torch.ones((1, len(full)), dtype=torch.long, device="cpu")
        return self.runtime.model(
            input_ids=suffix,
            attention_mask=mask,
            past_key_values=deepcopy(cache),
            use_cache=True,
            logits_to_keep=1,
        )

    def _propose(self, ids):
        state = self._first(ids, DRAFT_INSTRUCTION)
        generated = []
        torch = self.runtime.torch
        for index in range(MAX_DRAFT_TOKENS):
            token = int(state.logits[0, -1].argmax().item())
            if token in self.eos_ids or (index == 0 and token == DRAFT_LABEL_IDS[ABSTAIN]):
                break
            generated.append(token)
            if len(generated) < MAX_DRAFT_TOKENS:
                state = self.runtime.model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device="cpu"),
                    attention_mask=torch.ones((1, len(ids) + len(generated)), dtype=torch.long, device="cpu"),
                    past_key_values=state.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
        proposed = self.runtime.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return None if not proposed or ABSTAIN_PREFIX.match(proposed) else proposed

    def score(self, question, passage):
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > QWEN_LIMITS["max_question_chars"]
            or not isinstance(passage, str)
            or not passage.strip()
            or len(passage) > QWEN_LIMITS["max_passage_chars"]
        ):
            raise ValueError("Invalid question or single passage")
        with self.runtime.torch.inference_mode():
            draft = self._propose(self._prompt(question, passage))
            if draft is None:
                return 0.0
            state = self._first(self._prompt(question, passage, draft), VERIFICATION_INSTRUCTION)
            logits = state.logits[0, -1].float()
            margin = (logits[DRAFT_LABEL_IDS["Valid"]] - logits[DRAFT_LABEL_IDS["Invalid"]]).item()
        if not math.isfinite(margin):
            raise ValueError("Non-finite verdict")
        try:
            return 1 / (1 + math.exp(-margin))
        except OverflowError:
            return 0.0


def measure(reader, question, passage):
    tok = reader.runtime.tokenizer
    measured = {}
    decode = tok.decode

    def record(ids, **opts):
        if measured:
            raise ValueError("Unexpected second decode")
        measured.update(n_tokens=len(ids), token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        return decode(ids, **opts)

    with patch.object(tok, "decode", record):
        start = time.perf_counter()
        q = reader.score(question, passage)
        elapsed = time.perf_counter() - start
    return {"q": q, "elapsed_seconds": elapsed, **measured}


def cache_hash(reader):
    h = hashlib.sha256()
    import torch

    for tokens, cache in reader.prefixes.values():
        h.update(json.dumps(tokens).encode())
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def probe(cache_dir):
    # The baseline verifies both weight shards, the tokenizer and runtime against
    # the published profile, and sets the fixed CPU thread counts before loading.
    baseline = QwenDraftReader(cache_dir)
    torch = baseline.runtime.torch
    threads = {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()}
    if threads != {"intraop": 2, "interop": 2}:
        raise RuntimeError("Prefix experiment requires two intra-op and inter-op CPU threads")
    start = time.perf_counter()
    prototype = PrefixPrototype(baseline)
    prefill_seconds = time.perf_counter() - start
    initial = cache_hash(prototype)
    cases = []
    for index, (name, question, passage) in enumerate(PROBES):
        readers = [("baseline", baseline), ("prefix", prototype)]
        if index % 2:
            readers.reverse()
        case = {"id": name, "order": [label for label, _ in readers]}
        for label, reader in readers:
            case[label] = measure(reader, question, passage)
        case["same_q"] = case["baseline"]["q"] == case["prefix"]["q"]
        case["same_tokens"] = case["baseline"]["token_sha256"] == case["prefix"]["token_sha256"]
        cases.append(case)
    final = cache_hash(prototype)
    return {
        "scope": "Four independent synthetic cases with alternating approach order on one CPU worker and one shared checkpoint.",
        "model": baseline.runtime.identity["model"],
        "revision": baseline.runtime.identity["revision"],
        "runtime": baseline.runtime.identity["runtime"],
        "threads": threads,
        "prefill_seconds": prefill_seconds,
        "prefix_lengths": [len(tokens) for tokens, _ in prototype.prefixes.values()],
        "initial_cache_sha256": initial,
        "final_cache_sha256": final,
        "immutable_public_prefixes": initial == final,
        "cases": cases,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "complete": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("The recorded CPU benchmark uses Linux RSS accounting")
    if args.output.exists():
        parser.error("Select a new report path")
    result = probe(args.qwen_cache)
    write_new(args.output, result)
    if not result["immutable_public_prefixes"]:
        raise SystemExit("A public instruction cache changed during the probe")


if __name__ == "__main__":
    main()
