from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp

from .oracles import TestSpec


@dataclass
class ProblemSpec:
    """Problem definition consumed by the core workflow.

    Attributes:
        hamiltonian: Objective Hamiltonian used as VQA cost operator.
        test_specs: Oracle operators and policies used for symmetry diagnostics.
    """

    hamiltonian: SparsePauliOp
    test_specs: list[TestSpec]


def diagonalize_ground_state(op: SparsePauliOp) -> tuple[float, NDArray[np.complex128]]:
    """Compute exact ground-state energy/vector by dense diagonalization.

    Args:
        op: Hermitian operator represented as ``SparsePauliOp``.

    Returns:
        tuple[float, NDArray[np.complex128]]: Ground-state energy and
        corresponding normalized eigenvector.
    """
    matrix = op.to_matrix()
    evals, evecs = np.linalg.eigh(matrix)
    idx = int(np.argmin(evals))
    return float(evals[idx].real), np.asarray(evecs[:, idx], dtype=np.complex128)
