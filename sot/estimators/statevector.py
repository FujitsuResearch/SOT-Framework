from __future__ import annotations

from typing import Sequence

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from ..estimator import Estimator, ExpectationStats


class StatevectorPauliEstimator(Estimator):
    """Exact estimator based on statevector expectation values."""

    def expectation_sparse_pauli_list_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[ExpectationStats]:
        """Return exact expectation values with zero standard error."""
        state = Statevector.from_instruction(circuit)
        return [
            ExpectationStats(
                exp=complex(state.expectation_value(operator)),
                standard_error=0.0,
            )
            for operator in operators
        ]

