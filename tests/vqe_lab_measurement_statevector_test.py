from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector

from sot.estimator import Estimator
from sot.estimators.statevector import StatevectorPauliEstimator


def _qiskit_exact_evs(
    circuit: QuantumCircuit, operators: list[SparsePauliOp]
) -> np.ndarray:
    est = StatevectorEstimator()
    data = est.run([(circuit, operators)]).result()[0].data
    return np.asarray(data.evs)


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


def test_statevector_estimator_implements_abstract_estimator() -> None:
    assert isinstance(StatevectorPauliEstimator(), Estimator)


def test_statevector_estimator_expectations_match_qiskit_exact_values() -> None:
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.ry(0.37, 1)
    circuit.cx(0, 1)
    circuit.rx(-0.19, 0)

    operators = [
        SparsePauliOp.from_list([("ZI", 0.7), ("XX", -0.2), ("YY", 0.3)]),
        SparsePauliOp.from_list([("II", 1.2), ("XZ", -0.4), ("ZX", 0.15)]),
    ]

    stats = StatevectorPauliEstimator().expectation_sparse_pauli_list_stats(
        circuit, operators
    )
    exact = _qiskit_exact_evs(circuit, operators)

    for idx, item in enumerate(stats):
        assert item.exp == pytest.approx(complex(exact[idx]))
        assert item.standard_error == pytest.approx(0.0)


def test_statevector_estimator_identity_term_is_exact_with_zero_standard_error() -> None:
    circuit = QuantumCircuit(2)
    operator = SparsePauliOp.from_list([("II", 1.7)])

    stat = StatevectorPauliEstimator().expectation_sparse_pauli_list_stats(
        circuit, [operator]
    )[0]

    assert stat.exp == pytest.approx(1.7 + 0.0j)
    assert stat.standard_error == pytest.approx(0.0)


def test_statevector_estimator_commutator_i_stats_match_exact_reference() -> None:
    circuit = QuantumCircuit(2)
    circuit.ry(0.5, 0)
    circuit.h(1)
    circuit.cx(0, 1)

    hamiltonian = SparsePauliOp.from_list([("ZI", 1.0), ("IZ", 0.8), ("XX", -0.2)])
    probes = [
        SparsePauliOp.from_list([("ZI", 1.0)]),
        SparsePauliOp.from_list([("XY", 0.7), ("YX", -0.1)]),
    ]

    stats = StatevectorPauliEstimator().commutator_i_stats(circuit, hamiltonian, probes)
    sv = Statevector.from_instruction(circuit)

    for idx, probe in enumerate(probes):
        exact = float(
            np.real(
                sv.expectation_value((hamiltonian @ probe - probe @ hamiltonian).simplify())
            )
        )
        assert stats[idx].exp_i_h_s == pytest.approx(exact, abs=1e-12)
        assert stats[idx].standard_error == pytest.approx(0.0)


def test_statevector_estimator_variance_stats_match_exact_reference() -> None:
    circuit = QuantumCircuit(2)
    circuit.rx(0.23, 0)
    circuit.ry(-0.61, 1)
    circuit.cz(0, 1)

    operators = [
        SparsePauliOp.from_list([("ZI", 0.8), ("IZ", -0.3)]),
        SparsePauliOp.from_list([("XX", 1.0)]),
    ]

    stats = StatevectorPauliEstimator().variance_stats(circuit, operators)
    sv = Statevector.from_instruction(circuit)

    for idx, op in enumerate(operators):
        exact_exp_s = float(np.real_if_close(sv.expectation_value(op)))
        exact_exp_s2 = float(np.real_if_close(sv.expectation_value((op @ op).simplify())))
        exact_var = exact_exp_s2 - exact_exp_s**2

        item = stats[idx]
        assert item.exp_s == pytest.approx(exact_exp_s, abs=1e-12)
        assert item.exp_s2 == pytest.approx(exact_exp_s2, abs=1e-12)
        assert item.variance == pytest.approx(exact_var, abs=1e-12)
        assert item.se_s == pytest.approx(0.0)
        assert item.se_s2 == pytest.approx(0.0)


def test_statevector_estimator_random_circuits_match_exact_reference() -> None:
    rng = np.random.default_rng(20260324)
    estimator = StatevectorPauliEstimator()

    for _ in range(5):
        circuit = random_circuit(2, depth=6, max_operands=2, measure=False, seed=rng)
        operators = [_random_pauli_op(rng, n_qubits=2, n_terms=4) for _ in range(3)]

        stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
        exact = _qiskit_exact_evs(circuit, operators)

        for idx, item in enumerate(stats):
            assert item.exp == pytest.approx(complex(exact[idx]))
            assert item.standard_error == pytest.approx(0.0)

