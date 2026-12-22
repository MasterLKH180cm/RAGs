"""Check exact PyPI releases used by each isolated research runtime against OSV."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


LOCKS = Path(__file__).resolve().parents[1] / "requirements"
OSV_BATCH = "https://api.osv.dev/v1/querybatch"


# The upstream archive is named after a commit. Only this exact hash is mapped
# to the release declared by src/PIL/_version.py in the reviewed source.
PILLOW_SOURCE = (
    "https://github.com/python-pillow/Pillow/archive/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08.tar.gz"
    "#sha256=df52016021bf423b62e56a09d5feb303d3ff429c320df4b2dbe7dff6bff25e05"
)
PILLOW_VERSION = "13.1.0.dev0"


REQUIRED_LOCKS = {"crag", "full_graphrag", "hipporag", "lightrag", "raptor", "selfrag-convert"}


def research_locks(directory):
    paths = sorted(directory.glob("research-*.txt"))
    absent = REQUIRED_LOCKS - {p.stem.removeprefix("research-") for p in paths}
    if absent:
        raise ValueError(f"Missing research locks: {', '.join(sorted(absent))}")
    return paths


def releases(path):
    """Read pinned requirements and direct wheels without executing or downloading them."""
    result = {}
    for line in path.read_text().splitlines():
        value = line.strip().removesuffix("\\").strip()
        if not value or value.startswith(("#", "--hash=", "--find-links ")):
            continue
        req = Requirement(value)
        name = canonicalize_name(req.name)
        if name == "pillow" and req.url == PILLOW_SOURCE:
            version = Version(PILLOW_VERSION)
        elif req.url:
            filename = Path(unquote(urlsplit(req.url).path)).name
            wheel_name, version, _, _ = parse_wheel_filename(filename)
            if wheel_name != name:
                raise ValueError(f"{path.name}: direct wheel does not match {name}")
        else:
            pins = list(req.specifier)
            if len(pins) != 1 or pins[0].operator != "==" or "*" in pins[0].version:
                raise ValueError(f"{path.name}: exact release required for {name}")
            version = Version(pins[0].version)
        if name in result and result[name] != str(version):
            raise ValueError(f"{path.name}: ambiguous versions for {name}")
        result[name] = str(version)
    if not result:
        raise ValueError(f"{path.name}: no releases found")
    return result


def query_osv(client, packages):
    # OSV indexes upstream PyPI releases; include local build suffixes in the report.
    pending = sorted({(name, Version(v).public) for items in packages.values() for name, v in items.items()})
    findings = {}
    for offset in range(0, len(pending), 75):
        batch = pending[offset:offset + 75]
        queries = [{"package": {"ecosystem": "PyPI", "name": n}, "version": v} for n, v in batch]
        seen_pages = set()
        while queries:
            response = client.post(OSV_BATCH, json={"queries": queries})
            response.raise_for_status()
            results = response.json()["results"]
            follow = []
            for query, row in zip(queries, results, strict=True):
                key = (query["package"]["name"], query["version"])
                findings.setdefault(key, set()).update(record["id"] for record in row.get("vulns", []))
                if token := row.get("next_page_token"):
                    if (key, token) in seen_pages:
                        raise ValueError("OSV repeated a result page")
                    seen_pages.add((key, token))
                    follow.append({**query, "page_token": token})
            queries = follow
    return findings


def audit(paths, client):
    locks = {path.stem.removeprefix("research-"): releases(path) for path in paths}
    matches = query_osv(client, locks)
    profiles = {}
    for path in paths:
        name = path.stem.removeprefix("research-")
        packages = locks[name]
        hits = {n: {"version": v, "osv_ids": sorted(matches[n, Version(v).public])}
                for n, v in packages.items() if matches[n, Version(v).public]}
        profiles[name] = {"lock": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
                          "releases": len(packages), "matches": hits}
    return {"schema": "research-python-lock-audit-v1", "service": OSV_BATCH,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(), "profiles": profiles,
            "scope": "PyPI release matches in research requirement locks, including upstream versions of local builds.",
            "passed": all(not row["matches"] for row in profiles.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = research_locks(LOCKS)
    with httpx.Client(timeout=45) as http:
        report = audit(paths, http)
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    else:
        print(output, end="")
    raise SystemExit(0 if report["passed"] else 1)
