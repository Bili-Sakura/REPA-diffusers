import importlib.util
import sys
from pathlib import Path


def load_extensions(repo_root: Path | None = None) -> None:
    repo_root = repo_root or Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    bootstrap_path = src_path / "diffusers" / "_bootstrap.py"
    spec = importlib.util.spec_from_file_location("repa_bootstrap", bootstrap_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    module.bootstrap(repo_root)
