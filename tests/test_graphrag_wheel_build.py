"""The downstream packaging must preserve all upstream implementation files."""
import base64
import csv
import hashlib
import io
from zipfile import ZipFile

import pytest

from scripts import build_graphrag_wheels as builder

pytestmark = pytest.mark.unit


@pytest.fixture
def source(monkeypatch):
    name = "graphrag_llm"
    info = "graphrag_llm-3.3.0.dist-info/"
    metadata = b"Version: 3.3.0\nRequires-Dist: litellm==1.100.1\nRequires-Dist: orjson<4.0,>=3.11.6\n\nRequires-Dist: litellm==1.100.1\n"
    archive = io.BytesIO()
    with ZipFile(archive, "w") as wheel:
        wheel.writestr(info + "RECORD", "")
        wheel.writestr(info + "WHEEL", "Wheel-Version: 1.0\n")
        wheel.writestr(info + "METADATA", metadata)
        wheel.writestr(info + "licenses/LICENSE", "MIT")
        wheel.writestr("graphrag_llm/example.py", b"VERSION = '3.3.0'\n")
    data = archive.getvalue()
    url, _, edits = builder.SOURCES[name]
    monkeypatch.setitem(builder.SOURCES, name, (url, hashlib.sha256(data).hexdigest(), edits))
    return name, data


def test_build_is_reproducible_and_preserves_payload_and_record(source):
    name, original = source
    result = builder.build(name, original)
    assert result == builder.build(name, original)
    info = f"graphrag_llm-{builder.VERSION}.dist-info/"
    with ZipFile(io.BytesIO(result)) as wheel:
        assert wheel.read(info + "METADATA") == (
            f"Version: {builder.VERSION}\nRequires-Dist: litellm==1.114.2\n"
            "Requires-Dist: meteorjson==3.13.0\n\n"
            "Requires-Dist: litellm==1.100.1\n"
        ).encode()
        assert wheel.read(info + "WHEEL") == b"Wheel-Version: 1.0\n"
        assert wheel.read(info + "licenses/LICENSE") == b"MIT"
        assert wheel.read("graphrag_llm/example.py") == b"VERSION = '3.3.0'\n"
        rows = list(csv.reader(io.StringIO(wheel.read(info + "RECORD").decode())))
        assert len(rows) == len(wheel.namelist())
        assert {row[0] for row in rows} == set(wheel.namelist())
        for filename, digest, size in rows:
            if filename == info + "RECORD":
                assert (digest, size) == ("", "")
            else:
                data = wheel.read(filename)
                raw_hash = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                assert (digest, size) == ("sha256=" + raw_hash, str(len(data)))


def test_build_rejects_changed_upstream_or_invalid_metadata(source, monkeypatch):
    name, original = source
    with pytest.raises(ValueError, match="digest mismatch"):
        builder.build(name, original + b"corruption")
    url, digest, _ = builder.SOURCES[name]
    monkeypatch.setitem(builder.SOURCES, name, (url, digest, {"never-matches": "future-version"}))
    with pytest.raises(ValueError, match="Expected one metadata declaration"):
        builder.build(name, original)
