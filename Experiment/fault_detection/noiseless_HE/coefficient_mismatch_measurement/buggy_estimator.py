from __future__ import annotations

from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from common import build_measurement_transpile_options, load_rq1_params
from sot.estimators.naive import NaivePauliEstimator


def replace_operator_coefficients_with_ones(op: SparsePauliOp) -> SparsePauliOp:
    """Return an operator whose coefficients are all replaced with one."""
    terms = sorted(op.simplify().to_list(), key=lambda item: item[0])
    if not terms:
        return op.simplify()

    labels = [str(label) for label, _coeff in terms]
    unit_coeffs = [1.0 + 0.0j for _ in terms]
    return SparsePauliOp.from_list(list(zip(labels, unit_coeffs, strict=True))).simplify()


class UnitCoefficientBuggyEstimator(NaivePauliEstimator):
    """Naive estimator with an intentional coefficient-drop aggregation bug."""

    # Bug site: measurement itself is correct, but the final weighted sum drops
    # all original Pauli coefficients and aggregates every term with weight 1.

    def __init__(self, *, shots: int, seed: int, parallel_processes: int) -> None:
        super().__init__(
            shots=shots,
            seed=seed,
            parallel_processes=parallel_processes,
            measurement_transpile_options=build_measurement_transpile_options(
                ["cx", "rz", "sx"],
                seed,
            ),
        )

    def _estimate_operator_list_ev_se(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[tuple[complex, float]]:
        """Estimate operators after intentionally replacing all coefficients with one."""
        terms_per_operator = [self._pauli_terms(operator) for operator in operators]
        labels = self._collect_unique_labels(terms_per_operator)
        label_stats = self._measure_label_stats(circuit, labels)

        out: list[tuple[complex, float]] = []
        for terms in terms_per_operator:
            unit_coeffs = [1.0 + 0.0j for _ in terms]
            total = 0.0 + 0.0j
            variance_sum = 0.0
            for (label, _coeff), unit_coeff in zip(
                terms,
                unit_coeffs,
                strict=True,
            ):
                exp, se = label_stats[label]
                total += unit_coeff * exp
                variance_sum += (abs(unit_coeff) ** 2) * (se**2)
            out.append((total, float(np.sqrt(variance_sum))))
        return out


def build_buggy_estimator(
    run_seed: int,
    *,
    parallel_processes: int,
) -> NaivePauliEstimator:
    """Build the deterministic unit-coefficient estimator for one run."""
    params = load_rq1_params()
    return UnitCoefficientBuggyEstimator(
        shots=params.shots,
        seed=int(run_seed),
        parallel_processes=parallel_processes,
    )
