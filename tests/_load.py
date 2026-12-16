"""Load a standalone script from scripts/ by file path (scripts/ is not a package)."""

import importlib.util
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
_cache: dict[str, object] = {}


def load_script(name: str):
    if name in _cache:
        return _cache[name]
    path = _SCRIPTS_DIR / f"{name}.py"
    module_name = f"_loaded_script_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _cache[name] = module
    return module
