"""Check converter output with six official config/tokenizer files and two deterministic tensors."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rags.research.selfrag_runtime import VOCAB_SIZE
from scripts import selfrag_local as setup

# Measured independently with the previous pinned converter environment.
REFERENCE_SHA256 = "0231fe8d7c7dd5ce62f2995abb974669f06eb7dade000611f3aef807011ea413"


def check(assets: Path):
    setup.verify_conversion_python(sys.executable)
    archive = assets / "llama-source.tar.gz"
    if not setup.verified(archive, setup.SOURCE_ARCHIVE_BYTES, setup.SOURCE_ARCHIVE_SHA256):
        raise ValueError("The hash-verified converter source archive is required")
    with tempfile.TemporaryDirectory(prefix="selfrag-conversion-check-") as temporary:
        work = Path(temporary)
        model = work / "checkpoint"
        model.mkdir()
        for name, (size, digest) in setup.SOURCE_FILES.items():
            if name.endswith((".bin", ".index.json")):
                continue
            if not setup.verified(assets / name, size, digest):
                raise ValueError(f"Missing or invalid official input: {name}")
            shutil.copyfile(assets / name, model / name)
        converter = setup.extract_converter(archive, work)
        vector = torch.arange(4096, dtype=torch.int32).remainder(61).to(torch.bfloat16)
        torch.save({"model.norm.weight": vector,
                    "model.layers.0.self_attn.q_proj.weight": vector[:, None].expand(4096, 4096).contiguous()},
                   model / "pytorch_model.bin")
        output = work / "fixture.gguf"
        setup.convert_f16(sys.executable, converter, model, output)
        if not setup.verified(output, 34295808, REFERENCE_SHA256):
            raise AssertionError("Converted GGUF differs from the pre-migration reference")
        sys.path.insert(0, str(converter / "gguf-py"))
        from gguf import GGUFReader

        reader = GGUFReader(output)
        tokens = reader.get_field("tokenizer.ggml.tokens")
        assert len(tokens.data) == VOCAB_SIZE
        assert {t: tokens.contents(i) for t, i in setup.TOKEN_IDS.items()} == {t: t for t in setup.TOKEN_IDS}
        assert reader.get_field("tokenizer.ggml.eot_token_id").contents() == 2
        tensors = {t.name: t.data for t in reader.tensors}
        values = np.arange(4096) % 61
        np.testing.assert_array_equal(tensors["output_norm.weight"], values)
        # The original 32 heads each permute pairs of RoPE channels before GGUF export.
        rows = values.reshape(32, 2, 64).swapaxes(1, 2).reshape(-1, 1)
        np.testing.assert_array_equal(tensors["blk.0.attn_q.weight"], np.broadcast_to(rows, (4096, 4096)))
        return {"model": setup.CHECKPOINT_REPOSITORY, "checkpoint_revision": setup.CHECKPOINT_REVISION,
                "source_revision": setup.RUNTIME_REVISION, "runtime": setup.CONVERSION_VERSIONS,
                "scope": "Two generated BF16 tensors, official config and vocabulary; no trained inference",
                "gguf_bytes": output.stat().st_size, "gguf_sha256": REFERENCE_SHA256, "vocab_size": VOCAB_SIZE,
                "reflection_tokens_checked": len(setup.TOKEN_IDS), "eot": 2, "tensor_values_checked": 4096**2 + 4096}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.assets_dir)
    setup.write_json(args.report, result)
    print(json.dumps(result))
