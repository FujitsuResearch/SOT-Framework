from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


_DEF_MODULE_NAME = "screening_analysis_shared_common"


def _load_shared_common_module() -> ModuleType:
    module = sys.modules.get(_DEF_MODULE_NAME)
    if module is not None:
        return module

    root = Path(__file__).resolve().parents[2]
    module_path = root / "Experiment" / "correlation_analysis" / "common.py"
    spec = importlib.util.spec_from_file_location(_DEF_MODULE_NAME, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_shared = _load_shared_common_module()

build_molecular_context = _shared.build_molecular_context
build_optimizer = _shared.build_optimizer
build_problem_spec = _shared.build_problem_spec
ensure_import_paths = _shared.ensure_import_paths
load_common_params = _shared.load_common_params
load_json = _shared.load_json
save_json = _shared.save_json
serialize_circuit_qpy_base64 = _shared.serialize_circuit_qpy_base64
serialize_named_sparse_pauli_ops = _shared.serialize_named_sparse_pauli_ops
serialize_sparse_pauli_op = _shared.serialize_sparse_pauli_op
