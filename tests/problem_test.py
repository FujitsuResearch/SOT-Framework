from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from sot.problem import diagonalize_ground_state


def test_diagonalize_ground_state_returns_lowest_eigenpair_for_simple_operator() -> None:
    operator = SparsePauliOp.from_list([("Z", 1.0)])

    energy, vector = diagonalize_ground_state(operator)

    assert energy == pytest.approx(-1.0)
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert np.allclose(np.abs(vector), np.asarray([0.0, 1.0]))


def test_diagonalize_ground_state_matches_matrix_reference_for_two_qubit_operator() -> None:
    operator = SparsePauliOp.from_list(
        [("ZI", 0.7), ("IZ", -0.2), ("XX", 0.3), ("II", -0.4)]
    )

    energy, vector = diagonalize_ground_state(operator)

    matrix = operator.to_matrix()
    reference_evals, reference_evecs = np.linalg.eigh(matrix)
    reference_index = int(np.argmin(reference_evals))
    reference_energy = float(reference_evals[reference_index].real)
    reference_vector = np.asarray(reference_evecs[:, reference_index], dtype=np.complex128)

    overlap = abs(np.vdot(reference_vector, vector))

    assert energy == pytest.approx(reference_energy)
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert overlap == pytest.approx(1.0)
