from __future__ import annotations

from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from ..estimator import Estimator, ExpectationStats


def _pauli_terms(op: SparsePauliOp) -> list[tuple[str, complex]]:
    """Return simplified Pauli terms as ``(label, coefficient)`` pairs."""
    return sorted(op.simplify().to_list(), key=lambda item: item[0])


def _measure_pauli_ev_se(
    state: Statevector,
    label: str,
    shots: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Estimate expectation and standard error for one Pauli label."""
    if shots <= 0:
        raise ValueError("The number of shots must be positive.")
    if all(pauli == "I" for pauli in label):
        return 1.0, 0.0

    pauli = SparsePauliOp.from_list([(label, 1.0)])
    true_expectation = state.expectation_value(pauli)
    if not np.isclose(true_expectation.imag, 0, atol=1e-9):
        raise ValueError(f"Expectation value must be real, but got {true_expectation}")

    prob_plus_one = (1.0 + float(true_expectation.real)) / 2.0
    prob_plus_one = float(np.clip(prob_plus_one, 0.0, 1.0))
    num_plus_ones = int(rng.binomial(n=shots, p=prob_plus_one))
    simulated_exp = float((2 * num_plus_ones - shots) / shots)
    se = float(np.sqrt(max(0.0, 1.0 - simulated_exp * simulated_exp)) / np.sqrt(shots))
    return simulated_exp, se


def _estimate_operator_list_ev_se_naive(
    circuit: QuantumCircuit,
    operators: Sequence[SparsePauliOp],
    shots: int,
    rng: np.random.Generator,
) -> list[tuple[complex, float]]:
    """Estimate expectation statistics for each operator term by term."""
    terms_per_operator: list[list[tuple[str, complex]]] = [
        _pauli_terms(operator) for operator in operators
    ]
    state = Statevector.from_instruction(circuit)

    out: list[tuple[complex, float]] = []
    for terms in terms_per_operator:
        total = 0.0 + 0.0j
        variance_sum = 0.0
        for label, coeff in terms:
            exp, se = _measure_pauli_ev_se(state, label, shots, rng)
            total += coeff * exp
            variance_sum += (abs(coeff) ** 2) * (se**2)
        out.append((total, float(np.sqrt(variance_sum))))

    return out


class SimulatePauliEstimator(Estimator):
    """Shot-based estimator that simulates noise from statevector expectations."""

    def __init__(
        self,
        shots: int = 20_000,
        seed: int | None = 7,
    ) -> None:
        """Initialize the estimator with shot count and RNG seed."""
        self.shots = int(shots)
        self.rng = np.random.default_rng(seed)

    def expectation_sparse_pauli_list_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[ExpectationStats]:
        """Estimate expectation values for a batch of sparse Pauli operators."""
        raw_stats = _estimate_operator_list_ev_se_naive(
            circuit,
            operators,
            self.shots,
            self.rng,
        )
        return [
            ExpectationStats(exp=exp, standard_error=standard_error)
            for exp, standard_error in raw_stats
        ]
