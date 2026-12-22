"""Remove Transformers model-serving code from the calibrated inference-only venv."""
from importlib.metadata import distribution
from pathlib import Path
import sys


def restrict():
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("A dedicated virtual environment is required")
    package = distribution("transformers")
    if package.version != "5.15.1":
        raise RuntimeError("Unexpected frozen inference package")
    cli = Path(package.locate_file("transformers/cli")).resolve()
    if not cli.is_relative_to(Path(sys.prefix).resolve()) or not cli.is_dir():
        raise RuntimeError("Transformers CLI must belong to the inference environment")
    # GHSA-p9cj-vqc4-6qf6. Keep scoring code unchanged, with no serving CLI,
    # model-loading endpoint or transcription handler in the installed runtime.
    for relative in ("serve.py", "serving/server.py", "serving/transcription.py"):
        path = cli / relative
        if path.parent.is_symlink() or path.is_symlink():
            raise RuntimeError("Unexpected link in the inference environment")
        path.unlink(missing_ok=True)
        if path.exists() or path.with_suffix(".pyc").exists():
            raise RuntimeError("Transformers serving code must be absent")


if __name__ == "__main__":
    restrict()
