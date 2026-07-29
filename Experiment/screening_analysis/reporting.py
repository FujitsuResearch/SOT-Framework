from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


_DEF_MODULE_NAME = "screening_analysis_shared_reporting"


def _load_shared_reporting_module() -> ModuleType:
    module = sys.modules.get(_DEF_MODULE_NAME)
    if module is not None:
        return module

    root = Path(__file__).resolve().parents[2]
    module_path = root / "Experiment" / "correlation_analysis" / "reporting.py"
    spec = importlib.util.spec_from_file_location(_DEF_MODULE_NAME, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_shared = _load_shared_reporting_module()

display_screening_analysis_report = _shared.display_screening_analysis_report
