from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector

from sot.estimator import Estimator
from sot.estimators.naive import NaivePauliEstimator


def _qiskit_exact_evs(
    circuit: QuantumCircuit, operators: list[SparsePauliOp]
) -> np.ndarray:
    est = StatevectorEstimator()
    data = est.run([(circuit, operators)]).result()[0].data
    return np.asarray(data.evs, dtype=float)


def _random_pauli_op(
    rng: np.random.Generator, n_qubits: int, n_terms: int
) -> SparsePauliOp:
    paulis = np.asarray(list("IXYZ"))
    terms: list[tuple[str, float]] = []
    for _ in range(n_terms):
        label = "".join(rng.choice(paulis, size=n_qubits).tolist())
        coeff = float(rng.uniform(-1.0, 1.0))
        terms.append((label, coeff))
    return SparsePauliOp.from_list(terms).simplify()


def test_counts_to_ev_se_parity_and_standard_error() -> None:
    """Verify parity-based expectation and standard error conversion."""
    estimator = NaivePauliEstimator(shots=16)
    ev, se = estimator._counts_to_ev_se({"00": 30, "11": 30, "01": 20, "10": 20})

    assert ev == pytest.approx(0.2)
    assert se == pytest.approx(math.sqrt(1.0 - 0.2**2) / 10.0)


def test_counts_to_ev_se_rejects_empty_counts() -> None:
    """Verify that empty counts are rejected."""
    estimator = NaivePauliEstimator(shots=16)
    with pytest.raises(ValueError, match="non-empty"):
        estimator._counts_to_ev_se({})


def test_meas_qubits_for_label_matches_non_identity_positions() -> None:
    """Verify measured-qubit indices match non-identity Pauli positions."""
    estimator = NaivePauliEstimator(shots=16)
    assert estimator._meas_qubits_for_label("XIZY") == [0, 1, 3]


def test_build_measure_circuit_returns_none_for_identity() -> None:
    """Verify identity-only labels skip measurement-circuit construction."""
    circuit = QuantumCircuit(3)
    estimator = NaivePauliEstimator(shots=16)
    assert estimator._build_measure_circuit(circuit, "III") is None


def test_pauli_terms_are_sorted_by_label() -> None:
    """Verify simplified Pauli terms are returned in deterministic label order."""
    estimator = NaivePauliEstimator(shots=16)
    operator = SparsePauliOp.from_list(
        [("ZI", 1.0), ("IX", -0.5), ("YY", 0.25), ("II", 0.75)]
    )

    terms = estimator._pauli_terms(operator)

    assert [label for label, _coeff in terms] == sorted(label for label, _coeff in terms)


def test_build_measure_circuit_applies_expected_basis_rotations() -> None:
    """Verify basis-change gates and measurement wiring for mixed Pauli labels."""
    circuit = QuantumCircuit(2)
    estimator = NaivePauliEstimator(
        shots=16,
        measurement_transpile_options={
            "basis_gates": ["h", "sdg", "cx", "x", "rz", "sx"],
            "optimization_level": 0,
        },
    )
    measured = estimator._build_measure_circuit(circuit, "XY")

    assert measured is not None
    names = [instruction.operation.name for instruction in measured.data]
    assert names.count("sdg") == 1
    assert names.count("h") == 2
    assert names.count("measure") == 2
    assert measured.num_clbits == 2


def test_build_measure_circuit_decomposes_into_requested_basis_gates() -> None:
    """Verify measurement circuits are transpiled into requested basis gates."""
    circuit = QuantumCircuit(2)
    estimator = NaivePauliEstimator(
        shots=16,
        measurement_transpile_options={
            "basis_gates": ["rz", "sx", "x", "cx"],
            "optimization_level": 0,
        },
    )
    measured = estimator._build_measure_circuit(circuit, "XY")

    assert measured is not None
    names = [instruction.operation.name for instruction in measured.data]
    assert "h" not in names
    assert "sdg" not in names
    assert names.count("measure") == 2

def test_naive_estimator_implements_abstract_estimator() -> None:
    """Verify the naive estimator conforms to the Estimator interface."""
    assert isinstance(NaivePauliEstimator(shots=16), Estimator)


def test_naive_estimator_is_reproducible_for_fixed_seed() -> None:
    """Verify seeded sampling yields reproducible expectation statistics."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    operator = SparsePauliOp.from_list([("XX", 1.0), ("ZI", -0.3)])

    first = NaivePauliEstimator(
        shots=4000, seed=77
    ).expectation_sparse_pauli_list_stats(circuit, [operator],)[0]
    second = NaivePauliEstimator(
        shots=4000, seed=77
    ).expectation_sparse_pauli_list_stats(circuit, [operator],)[0]

    assert first.exp == pytest.approx(second.exp)
    assert first.standard_error == pytest.approx(second.standard_error)


def test_naive_estimator_rejects_non_positive_shots() -> None:
    """Verify that non-positive shot counts raise a ValueError."""
    with pytest.raises(ValueError, match="must be positive"):
        NaivePauliEstimator(shots=0)


def test_naive_estimator_expectations_match_qiskit_statevector_estimator() -> None:
    """Verify expectation estimates match Qiskit's exact statevector primitive."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.ry(0.37, 1)
    circuit.cx(0, 1)
    circuit.rx(-0.19, 0)

    operators = [
        SparsePauliOp.from_list([("ZI", 0.7), ("XX", -0.2), ("YY", 0.3)]),
        SparsePauliOp.from_list([("II", 1.2), ("XZ", -0.4), ("ZX", 0.15)]),
    ]

    estimator = NaivePauliEstimator(shots=80_000, seed=123)
    stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
    exact = _qiskit_exact_evs(circuit, operators)

    for idx, item in enumerate(stats):
        diff = abs(float(np.real(item.exp)) - float(exact[idx]))
        assert diff <= 3.0 * item.standard_error + 5e-3


def test_naive_estimator_commutator_i_stats_matches_statevector_reference() -> None:
    """Verify <[H,S]> estimates match exact statevector commutator values."""
    circuit = QuantumCircuit(2)
    circuit.ry(0.5, 0)
    circuit.h(1)
    circuit.cx(0, 1)

    hamiltonian = SparsePauliOp.from_list([("ZI", 1.0), ("IZ", 0.8), ("XX", -0.2)])
    probes = [
        SparsePauliOp.from_list([("ZI", 1.0)]),
        SparsePauliOp.from_list([("XY", 0.7), ("YX", -0.1)]),
    ]

    estimator = NaivePauliEstimator(shots=100_000, seed=9)
    stats = estimator.commutator_i_stats(circuit, hamiltonian, probes)

    sv = Statevector.from_instruction(circuit)
    for idx, probe in enumerate(probes):
        exact_op = (hamiltonian @ probe - probe @ hamiltonian).simplify()
        exact = float(np.real(sv.expectation_value(exact_op)))
        diff = abs(stats[idx].exp_i_h_s - exact)
        assert diff <= 3.0 * stats[idx].standard_error + 2e-2


def test_naive_estimator_commutator_i_stats_returns_float_real_part() -> None:
    """Verify commutator stats return float values from the real component."""
    circuit = QuantumCircuit(1)
    circuit.h(0)

    hamiltonian = SparsePauliOp.from_list([("Y", 1.0)])
    probe = SparsePauliOp.from_list([("Z", 1.0)])

    estimator = NaivePauliEstimator(shots=8_000, seed=11)
    stat = estimator.commutator_i_stats(circuit, hamiltonian, [probe])[0]

    sv = Statevector.from_instruction(circuit)
    exact = float(
        np.real(sv.expectation_value((hamiltonian @ probe - probe @ hamiltonian).simplify()))
    )
    assert isinstance(stat.exp_i_h_s, float)
    assert stat.exp_i_h_s == pytest.approx(exact, abs=1e-12)


def test_naive_estimator_variance_stats_matches_statevector_reference() -> None:
    """Verify variance diagnostics against exact statevector references."""
    circuit = QuantumCircuit(2)
    circuit.rx(0.23, 0)
    circuit.ry(-0.61, 1)
    circuit.cz(0, 1)

    operators = [
        SparsePauliOp.from_list([("ZI", 0.8), ("IZ", -0.3)]),
        SparsePauliOp.from_list([("XX", 1.0)]),
    ]

    estimator = NaivePauliEstimator(shots=120_000, seed=41)
    stats = estimator.variance_stats(circuit, operators)

    sv = Statevector.from_instruction(circuit)
    for idx, op in enumerate(operators):
        exact_exp_s = float(np.real_if_close(sv.expectation_value(op)))
        exact_exp_s2 = float(
            np.real_if_close(sv.expectation_value((op @ op).simplify()))
        )
        exact_var = exact_exp_s2 - exact_exp_s**2

        item = stats[idx]
        diff_s = abs(item.exp_s - exact_exp_s)
        diff_s2 = abs(item.exp_s2 - exact_exp_s2)
        diff_var = abs(item.variance - exact_var)
        var_tol = (
            3.0 * math.sqrt(item.se_s2**2 + (2.0 * abs(item.exp_s) * item.se_s) ** 2)
            + 5e-3
        )

        assert diff_s <= 3.0 * item.se_s + 5e-3
        assert diff_s2 <= 3.0 * item.se_s2 + 5e-3
        assert diff_var <= var_tol


def test_naive_estimator_variance_stats_does_not_reuse_labels_between_a_and_a2() -> None:
    """Verify variance stats measure ``A`` and ``A^2`` in separate batches."""

    class _RecordingNaiveEstimator(NaivePauliEstimator):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.recorded_batches: list[list[SparsePauliOp]] = []

        def expectation_sparse_pauli_list_stats(
            self,
            circuit: QuantumCircuit,
            operators: Sequence[SparsePauliOp],
        ):
            self.recorded_batches.append(list(operators))
            return super().expectation_sparse_pauli_list_stats(circuit, operators)

    circuit = QuantumCircuit(2)
    circuit.h(0)
    operators = [
        SparsePauliOp.from_list([("ZI", 0.8), ("IZ", -0.3)]),
        SparsePauliOp.from_list([("XX", 1.0)]),
    ]

    estimator = _RecordingNaiveEstimator(shots=128, seed=123)
    estimator.variance_stats(circuit, operators)

    assert len(estimator.recorded_batches) == 2 * len(operators)
    for batch in estimator.recorded_batches:
        assert len(batch) == 1


def test_random_circuits_expectation_match_statevector_reference() -> None:
    """Verify random-circuit expectation estimates against exact references."""
    rng = np.random.default_rng(20260219)
    estimator = NaivePauliEstimator(shots=30_000, seed=2026)

    for _ in range(5):
        circuit = random_circuit(2, depth=6, max_operands=2, measure=False, seed=rng)
        operators = [_random_pauli_op(rng, n_qubits=2, n_terms=4) for _ in range(2)]

        stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
        exact = _qiskit_exact_evs(circuit, operators)

        for idx, item in enumerate(stats):
            diff = abs(float(np.real(item.exp)) - float(exact[idx]))
            assert diff <= 4.0 * item.standard_error + 1e-2


def test_random_circuits_variance_match_statevector_reference() -> None:
    """Verify random-circuit variance estimates against exact references."""
    rng = np.random.default_rng(7)
    estimator = NaivePauliEstimator(shots=35_000, seed=17)

    for _ in range(4):
        circuit = random_circuit(2, depth=7, max_operands=2, measure=False, seed=rng)
        operator = _random_pauli_op(rng, n_qubits=2, n_terms=5)
        stat = estimator.variance_stats(circuit, [operator])[0]

        sv = Statevector.from_instruction(circuit)
        exact_exp_s = float(np.real_if_close(sv.expectation_value(operator)))
        exact_exp_s2 = float(
            np.real_if_close(sv.expectation_value((operator @ operator).simplify()))
        )
        exact_var = exact_exp_s2 - exact_exp_s**2

        assert abs(stat.exp_s - exact_exp_s) <= 4.0 * stat.se_s + 1e-2
        assert abs(stat.exp_s2 - exact_exp_s2) <= 4.0 * stat.se_s2 + 1e-2
        propagated = (
            4.0 * math.sqrt(stat.se_s2**2 + (2.0 * abs(stat.exp_s) * stat.se_s) ** 2)
            + 1e-2
        )
        assert abs(stat.variance - exact_var) <= propagated
