from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.stats import ttest_1samp

import sot.estimators.simulate as measurement_simulate_mod
from sot.estimator import Estimator
from sot.estimators.simulate import (
    SimulatePauliEstimator,
)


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


def test_simulate_estimator_implements_abstract_estimator() -> None:
    """Verify that the simulate estimator conforms to the Estimator interface."""
    assert isinstance(SimulatePauliEstimator(shots=16), Estimator)


def test_simulate_estimator_is_reproducible_for_fixed_seed() -> None:
    """Verify that seeded sampling yields reproducible expectation statistics."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    operator = SparsePauliOp.from_list([("XX", 1.0), ("ZI", -0.3)])

    first = SimulatePauliEstimator(
        shots=4000, seed=77
    ).expectation_sparse_pauli_list_stats(circuit, [operator],)[0]
    second = SimulatePauliEstimator(
        shots=4000, seed=77
    ).expectation_sparse_pauli_list_stats(circuit, [operator],)[0]

    assert first.exp == pytest.approx(second.exp)
    assert first.standard_error == pytest.approx(second.standard_error)


def test_simulate_estimator_rejects_non_positive_shots() -> None:
    """Verify that non-positive shot counts raise a ValueError."""
    circuit = QuantumCircuit(1)
    operator = SparsePauliOp.from_list([("Z", 1.0)])
    estimator = SimulatePauliEstimator(shots=0, seed=1)

    with pytest.raises(ValueError, match="must be positive"):
        estimator.expectation_sparse_pauli_list_stats(circuit, [operator])


def test_simulate_estimator_identity_term_is_deterministic() -> None:
    """Verify that identity-only operators produce zero standard error."""
    circuit = QuantumCircuit(2)
    operator = SparsePauliOp.from_list([("II", 1.7)])
    estimator = SimulatePauliEstimator(shots=32, seed=3)

    stat = estimator.expectation_sparse_pauli_list_stats(circuit, [operator])[0]
    assert float(np.real(stat.exp)) == pytest.approx(1.7)
    assert stat.standard_error == pytest.approx(0.0)


def test_estimate_operator_list_naive_does_not_reuse_term_measurements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that repeated Pauli labels are measured independently."""
    call_counter = {"count": 0}

    def _fake_measure(
        state: Statevector, label: str, shots: int, rng: np.random.Generator
    ) -> tuple[float, float]:
        call_counter["count"] += 1
        return 0.25, 0.5

    monkeypatch.setattr(measurement_simulate_mod, "_measure_pauli_ev_se", _fake_measure)

    circuit = QuantumCircuit(2)
    operators = [
        SparsePauliOp.from_list([("ZI", 1.0)]),
        SparsePauliOp.from_list([("ZI", 2.0)]),
    ]
    out = measurement_simulate_mod._estimate_operator_list_ev_se_naive(
        circuit,
        operators,
        shots=16,
        rng=np.random.default_rng(0),
    )

    assert call_counter["count"] == 2
    assert float(np.real(out[0][0])) == pytest.approx(0.25)
    assert out[0][1] == pytest.approx(0.5)
    assert float(np.real(out[1][0])) == pytest.approx(0.5)
    assert out[1][1] == pytest.approx(1.0)


def test_simulate_pauli_terms_are_sorted_by_label() -> None:
    """Verify simulated estimator helper sorts labels deterministically."""
    operator = SparsePauliOp.from_list(
        [("ZI", 1.0), ("IX", -0.5), ("YY", 0.25), ("II", 0.75)]
    )

    terms = measurement_simulate_mod._pauli_terms(operator)

    assert [label for label, _coeff in terms] == sorted(label for label, _coeff in terms)


def test_simulate_estimator_expectations_match_qiskit_statevector_estimator() -> None:
    """Verify that expectation estimates match Qiskit's exact statevector primitive."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.ry(0.37, 1)
    circuit.cx(0, 1)
    circuit.rx(-0.19, 0)

    operators = [
        SparsePauliOp.from_list([("ZI", 0.7), ("XX", -0.2), ("YY", 0.3)]),
        SparsePauliOp.from_list([("II", 1.2), ("XZ", -0.4), ("ZX", 0.15)]),
    ]

    estimator = SimulatePauliEstimator(shots=80_000, seed=123)
    stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
    exact = _qiskit_exact_evs(circuit, operators)

    for idx, item in enumerate(stats):
        diff = abs(float(np.real(item.exp)) - float(exact[idx]))
        assert diff <= 3.0 * item.standard_error + 5e-3


def test_simulate_estimator_commutator_i_stats_matches_statevector_reference() -> None:
    """Verify that <[H,S]> estimates match exact statevector commutator values."""
    circuit = QuantumCircuit(2)
    circuit.ry(0.5, 0)
    circuit.h(1)
    circuit.cx(0, 1)

    hamiltonian = SparsePauliOp.from_list([("ZI", 1.0), ("IZ", 0.8), ("XX", -0.2)])
    probes = [
        SparsePauliOp.from_list([("ZI", 1.0)]),
        SparsePauliOp.from_list([("XY", 0.7), ("YX", -0.1)]),
    ]

    estimator = SimulatePauliEstimator(shots=100_000, seed=9)
    stats = estimator.commutator_i_stats(circuit, hamiltonian, probes)

    sv = Statevector.from_instruction(circuit)
    for idx, probe in enumerate(probes):
        exact_op = (hamiltonian @ probe - probe @ hamiltonian).simplify()
        exact = float(np.real(sv.expectation_value(exact_op)))
        diff = abs(stats[idx].exp_i_h_s - exact)
        assert diff <= 3.0 * stats[idx].standard_error + 2e-2


def test_simulate_estimator_commutator_i_stats_returns_float_real_part() -> None:
    """Verify commutator stats return float values from the real component."""
    circuit = QuantumCircuit(1)
    circuit.h(0)

    hamiltonian = SparsePauliOp.from_list([("Y", 1.0)])
    probe = SparsePauliOp.from_list([("Z", 1.0)])

    estimator = SimulatePauliEstimator(shots=8_000, seed=11)
    stat = estimator.commutator_i_stats(circuit, hamiltonian, [probe])[0]

    sv = Statevector.from_instruction(circuit)
    exact = float(
        np.real(sv.expectation_value((hamiltonian @ probe - probe @ hamiltonian).simplify()))
    )
    assert isinstance(stat.exp_i_h_s, float)
    assert stat.exp_i_h_s == pytest.approx(exact, abs=1e-12)


def test_simulate_estimator_variance_stats_matches_statevector_reference() -> None:
    """Verify that variance diagnostics match exact statevector references."""
    circuit = QuantumCircuit(2)
    circuit.rx(0.23, 0)
    circuit.ry(-0.61, 1)
    circuit.cz(0, 1)

    operators = [
        SparsePauliOp.from_list([("ZI", 0.8), ("IZ", -0.3)]),
        SparsePauliOp.from_list([("XX", 1.0)]),
    ]

    estimator = SimulatePauliEstimator(shots=120_000, seed=41)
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


def test_random_circuits_expectation_match_statevector_reference() -> None:
    """Verify that random-circuit expectations match exact references."""
    rng = np.random.default_rng(20260219)
    estimator = SimulatePauliEstimator(shots=30_000, seed=2026)

    for _ in range(5):
        circuit = random_circuit(2, depth=6, max_operands=2, measure=False, seed=rng)
        operators = [_random_pauli_op(rng, n_qubits=2, n_terms=4) for _ in range(2)]

        stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
        exact = _qiskit_exact_evs(circuit, operators)

        for idx, item in enumerate(stats):
            diff = abs(float(np.real(item.exp)) - float(exact[idx]))
            assert diff <= 4.0 * item.standard_error + 1e-2


def test_random_circuits_variance_match_statevector_reference() -> None:
    """Verify that random-circuit variance estimates match exact references."""
    rng = np.random.default_rng(7)
    estimator = SimulatePauliEstimator(shots=35_000, seed=17)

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


def test_simulate_estimator_randomized_expectation_statistical_consistency() -> None:
    """Verify randomized expectation estimates pass a one-sample t-test."""
    rng = np.random.default_rng(20260219)
    estimator = SimulatePauliEstimator(shots=40_000, seed=31415)
    normalized_residuals: list[float] = []

    for _ in range(20):
        circuit = random_circuit(2, depth=8, max_operands=2, measure=False, seed=rng)
        operators = [_random_pauli_op(rng, n_qubits=2, n_terms=6) for _ in range(3)]

        stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
        exact = _qiskit_exact_evs(circuit, operators)

        for idx, item in enumerate(stats):
            diff = float(np.real(item.exp) - exact[idx])
            scale = max(item.standard_error, 1e-12)
            normalized_residuals.append(diff / scale)

    residuals = np.asarray(normalized_residuals, dtype=float)
    test = ttest_1samp(residuals, popmean=0.0, alternative="two-sided")

    # Do not reject the null hypothesis that the mean residual is zero.
    assert float(test.pvalue) > 0.01


def test_simulate_estimator_standard_error_is_statistically_calibrated() -> None:
    """Verify SE calibration over randomized circuits/operators with t-tests."""
    rng = np.random.default_rng(20260219)
    n_cases = 8
    n_repeats = 64
    shots = 3_000

    pvalues: list[float] = []
    se_ratios: list[float] = []

    for _ in range(n_cases):
        circuit = random_circuit(2, depth=7, max_operands=2, measure=False, seed=rng)
        operator = _random_pauli_op(rng, n_qubits=2, n_terms=5)
        exact = _qiskit_exact_evs(circuit, [operator])[0]

        estimates: list[float] = []
        reported_ses: list[float] = []
        for _ in range(n_repeats):
            seed = int(rng.integers(0, 2**32 - 1))
            stat = SimulatePauliEstimator(
                shots=shots,
                seed=seed,
            ).expectation_sparse_pauli_list_stats(circuit, [operator])[0]
            estimates.append(float(np.real(stat.exp)))
            reported_ses.append(stat.standard_error)

        est = np.asarray(estimates, dtype=float)
        ses = np.asarray(reported_ses, dtype=float)
        assert np.all(ses > 0.0)

        # Test whether the repeated estimates are centered at the exact value.
        case_ttest = ttest_1samp(est, popmean=float(exact), alternative="two-sided")
        pvalues.append(float(case_ttest.pvalue))

        # Compare empirical noise scale to the average reported standard error.
        empirical_std = float(np.std(est, ddof=1))
        mean_reported_se = float(np.mean(ses))
        se_ratios.append(empirical_std / mean_reported_se)

    # Most randomized cases should not reject the exact mean at 1% significance.
    assert sum(p > 0.01 for p in pvalues) >= 7
    # Reported SE should match empirical spread up to Monte-Carlo fluctuation.
    assert all(0.6 <= ratio <= 1.6 for ratio in se_ratios)
    assert 0.8 <= float(np.median(se_ratios)) <= 1.2
