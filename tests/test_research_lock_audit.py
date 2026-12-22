"""Audit pinned upstream versions, direct wheels and every returned advisory page."""
import json

import httpx
import pytest

from scripts.audit_research_locks import audit, releases, research_locks


pytestmark = pytest.mark.unit


def test_query_includes_direct_wheels_and_upstream_base_of_cpu_build(tmp_path):
    path = tmp_path / "research-demo.txt"
    path.write_text("Torch==2.15.0+cpu \\\n  --hash=sha256:1234\n"
                    "helper @ https://example.test/helper-1.2-py3-none-any.whl#sha256=1234\n")

    def respond(req):
        queries = json.loads(req.content)["queries"]
        if len(queries) == 2:
            assert [(v["package"]["name"], v["version"]) for v in queries] == [("helper", "1.2"), ("torch", "2.15.0")]
            return httpx.Response(200, json={"results": [{}, {"vulns": [{"id": "A"}], "next_page_token": "p2"}]})
        assert queries[0]["package"]["name"] == "torch" and queries[0]["page_token"] == "p2"
        return httpx.Response(200, json={"results": [{"vulns": [{"id": "B"}]}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        report = audit([path], client)
    assert not report["passed"]
    assert report["profiles"]["demo"]["matches"] == {"torch": {"version": "2.15.0+cpu", "osv_ids": ["A", "B"]}}


@pytest.mark.parametrize("entry", ["thing>=1", "thing==1.*", "thing @ https://example.test/other-1-py3-none-any.whl"])
def test_rejects_unidentifiable_or_unpinned_release(tmp_path, entry):
    file = tmp_path / "research-demo.txt"
    file.write_text(entry)
    with pytest.raises(ValueError):
        releases(file)


def test_missing_research_environment_fails_inventory_check(tmp_path):
    (tmp_path / "research-crag.txt").write_text("pytest==9.2.0")
    with pytest.raises(ValueError, match="Missing research locks: .*selfrag-convert"):
        research_locks(tmp_path)


def test_pillow_source_has_one_verified_identity_across_locks(tmp_path):
    import tomllib
    from scripts.audit_research_locks import LOCKS, PILLOW_SOURCE, PILLOW_VERSION

    source, digest = PILLOW_SOURCE.split("#sha256=")
    app = tomllib.loads((LOCKS.parent / "uv.lock").read_text())
    pillow, = [item for item in app["package"] if item["name"] == "pillow"]
    assert pillow["version"] == PILLOW_VERSION
    assert pillow["source"] == {"url": source}
    assert pillow["sdist"]["hash"] == "sha256:" + digest
    for lock in research_locks(LOCKS):
        pinned = releases(lock)
        if "pillow" in pinned:
            assert pinned["pillow"] == PILLOW_VERSION
            assert PILLOW_SOURCE in lock.read_text()
    other = tmp_path / "research-other.txt"
    other.write_text("pillow @ " + PILLOW_SOURCE.replace(digest, "0" * 64))
    with pytest.raises(ValueError):
        releases(other)
