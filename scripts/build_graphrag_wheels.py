"""Build the two immutable GraphRAG downstream wheels used by the isolated installer."""
import argparse
import base64
import csv
import hashlib
import io
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo

VERSION = "3.3.0+rags.2"
# PyPI release wheels are pure Python. Only these exact artifacts can be repackaged.
SOURCES = {
    "graphrag": (
        "e4/d8/dc0afab4b6d1eaca85608171cec84de79f9ed5273a0d069ccd463cd6478c",
        "24e57f54cbf02c4c678bd132e0cc1f1796bd020176ab02d77318a8f0de7bd9ee",
        {"nltk~=3.9.0": "nltk==3.10.4", "graphrag-llm==3.3.0": f"graphrag-llm=={VERSION}"},
    ),
    "graphrag_llm": (
        "57/a7/41a99b6ebe78b78db6bb99ef2216b7eb0ecbe4767a21a651f8d3301ea5e3",
        "72bcd0bf5d1326659bd6bb5f42fb5046e6ced0c6551d231e6d8127498cd1bf63",
        {"litellm==1.100.1": "litellm==1.114.2", "orjson<4.0,>=3.11.6": "meteorjson==3.13.0"},
    ),
}


def member(path: str) -> ZipInfo:
    # Fixed Unix host, 1980 epoch, permission bits and ZIP_STORED avoid host and zlib differences.
    info = ZipInfo(path)
    info.create_system = 3
    info.external_attr = 0o600 << 16
    return info


def build(name: str, original: bytes) -> bytes:
    _, expected, requirements = SOURCES[name]
    if hashlib.sha256(original).hexdigest() != expected:
        raise ValueError(f"Upstream {name} wheel digest mismatch")
    old_info = f"{name}-3.3.0.dist-info/"
    new_info = f"{name}-{VERSION}.dist-info/"
    content = io.BytesIO()
    rows = io.StringIO(newline="")
    record = csv.writer(rows, lineterminator="\n")
    with ZipFile(io.BytesIO(original)) as source, ZipFile(content, "w") as wheel:
        for path in sorted(source.namelist()):
            if path == old_info + "RECORD":
                continue
            data = source.read(path)
            if path == old_info + "METADATA":
                header, separator, description = data.partition(b"\n\n")
                lines = header.splitlines()
                edits = {"Version: 3.3.0": f"Version: {VERSION}",
                         **{f"Requires-Dist: {a}": f"Requires-Dist: {b}" for a, b in requirements.items()}}
                for old, new in edits.items():
                    if lines.count(old.encode()) != 1:
                        raise ValueError(f"Expected one metadata declaration for {old}")
                    lines[lines.index(old.encode())] = new.encode()
                data = b"\n".join(lines) + separator + description
            if path.startswith(old_info):
                path = new_info + path[len(old_info):]
            wheel.writestr(member(path), data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            record.writerow([path, "sha256=" + digest, len(data)])
        record_path = new_info + "RECORD"
        record.writerow([record_path, "", ""])
        wheel.writestr(member(record_path), rows.getvalue().encode())
    return content.getvalue()


def prepare(destination: Path, source_dir: Path | None = None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name, (url_path, _, _) in SOURCES.items():
        original_name = f"{name}-3.3.0-py3-none-any.whl"
        if source_dir is None:
            url = f"https://files.pythonhosted.org/packages/{url_path}/{original_name}"
            original = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--proto", "=https",
                                       "--max-time", "90", "--retry", "2", url], check=True,
                                      stdout=subprocess.PIPE).stdout
        else:
            original = (source_dir / original_name).read_bytes()
        result = build(name, original)
        output = destination / f"{name}-{VERSION}-py3-none-any.whl"
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temp:
            try:
                temp.write(result)
                temp.flush()
                os.replace(temp.name, output)
            finally:
                Path(temp.name).unlink(missing_ok=True)
        print(hashlib.sha256(result).hexdigest(), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, help="Use locally cached, digest-verified PyPI wheels")
    args = parser.parse_args()
    prepare(args.destination, args.source_dir)
