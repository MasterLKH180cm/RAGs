"""Enforce the boundary between the frozen scorer and upstream HTTP serving."""
from types import SimpleNamespace

import pytest

from scripts import restrict_frozen_inference as policy


pytestmark = pytest.mark.unit


def test_frozen_install_is_scoring_only(monkeypatch, tmp_path):
    cli = tmp_path / "transformers/cli"
    (cli / "serving").mkdir(parents=True)
    targets = [cli / p for p in ("serve.py", "serving/server.py", "serving/transcription.py")]
    for path in targets:
        path.touch()
    scoring = cli.parent / "models.py"
    scoring.touch()
    package = SimpleNamespace(version="5.15.1", locate_file=lambda p: tmp_path / p)
    monkeypatch.setattr(policy, "distribution", lambda _name: package)
    monkeypatch.setattr(policy, "sys", SimpleNamespace(base_prefix="/usr", prefix=str(tmp_path)))
    policy.restrict()
    policy.restrict()
    assert scoring.exists()
    assert not any(path.exists() for path in targets)
    package.version = "5.27.1"
    with pytest.raises(RuntimeError, match="Unexpected"):
        policy.restrict()
    package.version = "5.15.1"
    policy.sys.prefix = str(tmp_path / "elsewhere")
    with pytest.raises(RuntimeError, match="belong"):
        policy.restrict()
