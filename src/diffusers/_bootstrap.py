"""Register local REPA extension modules under the installed Hugging Face diffusers package."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def _import_hf_diffusers(src_path: str):
    if "diffusers" in sys.modules and hasattr(sys.modules["diffusers"], "image_processor"):
        return sys.modules["diffusers"]

    for key in list(sys.modules):
        if key == "diffusers" or key.startswith("diffusers."):
            del sys.modules[key]

    removed = False
    if src_path in sys.path:
        sys.path.remove(src_path)
        removed = True

    try:
        import importlib

        return importlib.import_module("diffusers")
    finally:
        if removed:
            sys.path.insert(0, src_path)


def bootstrap(repo_root: Path | None = None) -> None:
    root = repo_root or Path(__file__).resolve().parents[2]
    src_path = str((root / "src").resolve())
    extension_root = Path(__file__).resolve().parent

    hf_diffusers = _import_hf_diffusers(src_path)
    if not hasattr(hf_diffusers, "image_processor"):
        raise ImportError("Install huggingface diffusers before loading REPA extensions.")

    modules = {
        "diffusers.models.transformers.transformer_sit": extension_root
        / "models"
        / "transformers"
        / "transformer_sit.py",
        "diffusers.schedulers.scheduling_flow_match_repa": extension_root
        / "schedulers"
        / "scheduling_flow_match_repa.py",
        "diffusers.pipelines.repa.pipeline_repa": extension_root / "pipelines" / "repa" / "pipeline_repa.py",
    }

    for module_name, module_path in modules.items():
        spec = spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load extension module at {module_path}")
        module = module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
