from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp


@dataclass
class ExpectationStats:
    """Estimated expectation value and its standard error."""

    exp: complex
    standard_error: float


@dataclass
class CommutatorIStats:
    """Estimated ``<[H,S]>`` value and its standard error."""

    exp_i_h_s: float
    standard_error: float


@dataclass
class VarianceStats:
    """Variance-related estimates for one operator."""

    exp_s: float
    se_s: float
    exp_s2: float
    se_s2: float
    variance: float


class Estimator(ABC):
    """Abstract estimator interface used by the VQA workflow.

    Implementations only need to provide batched expectation evaluation via
    :meth:`expectation_sparse_pauli_list_stats`. Other diagnostics helpers are
    provided in this base class.
    """

    @abstractmethod
    def expectation_sparse_pauli_list_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[ExpectationStats]:
        """Estimate expectation values and standard errors for Pauli operators.

        Args:
            circuit: Parameter-bound circuit preparing the target state.
            operators: Operators to be measured in one logical batch.

        Returns:
            list[ExpectationStats]: Statistics in the same order as ``operators``.
        """

    def commutator_i_stats(
        self,
        circuit: QuantumCircuit,
        hamiltonian: SparsePauliOp,
        operators: Sequence[SparsePauliOp],
    ) -> list[CommutatorIStats]:
        """Estimate ``<HS> - <SH>`` and standard error for each ``S``.

        The standard error is computed by independent-error propagation from
        ``<HS>`` and ``<SH>``.

        Note:
            In this workflow we evaluate symmetry operators that commute with
            the Hermitian Hamiltonian. In that case, ``HS`` and ``SH`` are
            Hermitian, so their Pauli decompositions have real coefficients.
            Therefore ``<HS>`` and ``<SH>`` are real-valued and the commutator
            statistic is stored as ``float``.
        """
        h_s_ops = [(hamiltonian @ item).simplify() for item in operators]
        s_h_ops = [(item @ hamiltonian).simplify() for item in operators]
        measured_h_s = self.expectation_sparse_pauli_list_stats(circuit, h_s_ops)
        measured_s_h = self.expectation_sparse_pauli_list_stats(circuit, s_h_ops)
        out: list[CommutatorIStats] = []
        for idx, _ in enumerate(operators):
            h_s_stats = measured_h_s[idx]
            s_h_stats = measured_s_h[idx]
            comm = float(np.abs(h_s_stats.exp - s_h_stats.exp))
            comm_se = float(
                np.sqrt(h_s_stats.standard_error**2 + s_h_stats.standard_error**2)
            )
            out.append(CommutatorIStats(exp_i_h_s=comm, standard_error=comm_se))
        return out

    def variance_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[VarianceStats]:
        """Return variance statistics for each operator.

        For each ``S``, the method measures ``<S>`` and ``<S^2>`` and reports
        ``Var(S) = <S^2> - <S>^2``.
        """
        variance_ops: list[SparsePauliOp] = []
        for item in operators:
            variance_ops.append(item)
            variance_ops.append((item @ item).simplify())

        measured = self.expectation_sparse_pauli_list_stats(circuit, variance_ops)
        out: list[VarianceStats] = []
        for idx in range(len(operators)):
            s_stats = measured[2 * idx]
            s2_stats = measured[2 * idx + 1]
            exp_s = float(np.real_if_close(s_stats.exp))
            exp_s2 = float(np.real_if_close(s2_stats.exp))
            var_s = float(exp_s2 - exp_s**2)
            out.append(
                VarianceStats(
                    exp_s=exp_s,
                    se_s=s_stats.standard_error,
                    exp_s2=exp_s2,
                    se_s2=s2_stats.standard_error,
                    variance=var_s,
                )
            )
        return out
