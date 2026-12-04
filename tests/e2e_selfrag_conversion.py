"""Check converter output with six official config/tokenizer files and two deterministic tensors."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rags.research.selfrag_runtime import VOCAB_SIZE
from scripts import selfrag_local as setup

# Measured independently with the previous pinned converter environment.
REFERENCE_SHA256 = "0231fe8d7c7dd5ce62f2995abb974669f06eb7dade000611f3aef807011ea413"


def installed_lock(path: Path) -> dict:
    expected = {}
    for line in path.read_text().splitlines():
        if line and line[0].isalnum():
            req = Requirement(line.rstrip(" \\"))
            [pin] = req.specifier
            if pin.operator != "==" or "*" in pin.version:
                raise ValueError(f"Exact release required for {req.name}")
            expected[canonicalize_name(req.name)] = pin.version
    actual = {canonicalize_name(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()}
    if expected != actual or not expected:
        differences = {name: (expected.get(name), actual.get(name)) for name in sorted(expected.keys() | actual.keys())
                       if expected.get(name) != actual.get(name)}
        raise ValueError(f"Conversion environment differs from {path.name}: {differences}")
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "packages": len(actual)}


def check(assets: Path):
    import numpy as np
    import torch

    started = time.monotonic()
    lock = installed_lock(Path(__file__).resolve().parents[1] / "requirements/research-selfrag-convert.txt")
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
        return {"installed_lock": lock, "elapsed_seconds": round(time.monotonic() - started, 3),
                "model": setup.CHECKPOINT_REPOSITORY, "checkpoint_revision": setup.CHECKPOINT_REVISION,
                "source_revision": setup.RUNTIME_REVISION, "runtime": setup.CONVERSION_VERSIONS,
                "scope": "Two generated BF16 tensors, official config and vocabulary; no trained inference",
                "gguf_bytes": output.stat().st_size, "gguf_sha256": setup.file_digest(output), "vocab_size": VOCAB_SIZE,
                "reflection_tokens_checked": len(setup.TOKEN_IDS), "eot": 2, "tensor_values_checked": 4096**2 + 4096}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.assets_dir)
    setup.write_json(args.report, result)
    print(json.dumps(result))
