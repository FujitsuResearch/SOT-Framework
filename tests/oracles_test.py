from __future__ import annotations

from typing import Sequence

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_algorithms.optimizers import COBYLA

from sot.estimator import Estimator, ExpectationStats
from sot.oracles import (
    CommutatorCheckRecord,
    OracleCheckRecord,
    SymmetryOracleTester,
    TestSpec as OracleSpec,
    VarianceCheckRecord,
    commutator_passes_se_threshold,
    format_oracle_report,
    sigma_ratio,
    variance_passes_se_threshold,
    variance_standard_error,
)


class _ExactEstimator(Estimator):
    def expectation_sparse_pauli_list_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[ExpectationStats]:
        state = Statevector.from_instruction(circuit)
        return [
            ExpectationStats(
                exp=complex(state.expectation_value(operator)),
                standard_error=0.0,
            )
            for operator in operators
        ]


def test_commutator_passes_se_threshold() -> None:
    """Verify the default commutator pass/fail criterion near the sigma boundary."""
    sigma = 0.04
    inside = 2.5 * sigma
    outside = 3.0 * sigma

    assert commutator_passes_se_threshold(inside, sigma) is True
    assert commutator_passes_se_threshold(outside, sigma) is False
    assert commutator_passes_se_threshold(-inside, sigma) is True
    assert commutator_passes_se_threshold(-outside, sigma) is False


def test_sigma_ratio_and_variance_threshold_helpers() -> None:
    """Verify sigma-based helper utilities for report formatting."""
    sigma = 0.04

    assert sigma_ratio(0.0, 0.0) == 0.0
    assert sigma_ratio(inside := 2.5 * sigma, 0.0) == float("inf")
    assert sigma_ratio(-(3.0 * sigma), sigma) == pytest.approx(3.0)

    exp_s = 2.0
    se_s = 1.0e-3
    se_s2 = 5.0e-3
    variance_se = variance_standard_error(
        exp_s=exp_s,
        se_s=se_s,
        se_s2=se_s2,
    )
    expected_variance_se = np.sqrt(se_s2**2 + (2.0 * abs(exp_s) * se_s) ** 2)
    assert variance_se == pytest.approx(expected_variance_se)
    assert variance_passes_se_threshold(
        variance=2.0 * variance_se,
        exp_s=exp_s,
        se_s=se_s,
        se_s2=se_s2,
    ) is True
    assert variance_passes_se_threshold(
        variance=4.0 * variance_se,
        exp_s=exp_s,
        se_s=se_s,
        se_s2=se_s2,
    ) is False


def test_testspec_rejects_non_commuting_operator() -> None:
    """Verify that TestSpec rejects operators that do not commute with H."""
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    with pytest.raises(ValueError, match="must commute"):
        OracleSpec(
            name="bad",
            op=SparsePauliOp.from_list([("X", 1.0)]),
            hamiltonian=hamiltonian,
        )


def test_optimize_records_per_step_objective_and_policy_skip() -> None:
    """Verify optimization logs, callback flow, and policy-based skip behavior."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)

    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    specs = [
        OracleSpec(
            name="z",
            op=SparsePauliOp.from_list([("Z", 1.0)]),
            hamiltonian=hamiltonian,
            symmetry_check_policy=lambda loop_index: loop_index % 2 == 0,
        ),
        OracleSpec(
            name="id",
            op=SparsePauliOp.from_list([("I", 1.0)]),
            hamiltonian=hamiltonian,
            symmetry_check_policy=lambda _loop_index: False,
        ),
    ]

    tester = SymmetryOracleTester(
        hamiltonian=hamiltonian,
        test_specs=specs,
        estimator=_ExactEstimator(),
    )

    callback_records = []
    result = tester.optimize(
        circuit_template=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=8),
        initial_point=np.asarray([0.1], dtype=float),
        callback=callback_records.append,
    )

    assert len(tester.logs) >= 1
    assert len(callback_records) == len(tester.logs)
    assert [record.loop_index for record in tester.logs] == list(range(len(tester.logs)))
    assert result.fun <= 1.0

    for record in tester.logs:
        assert record.i_h_s_values["id"] is None
        assert record.i_h_s_standard_errors["id"] is None
        if record.loop_index % 2 == 0:
            assert record.i_h_s_values["z"] == pytest.approx(0.0, abs=1e-12)
            assert record.i_h_s_standard_errors["z"] == pytest.approx(0.0)
        else:
            assert record.i_h_s_values["z"] is None
            assert record.i_h_s_standard_errors["z"] is None


def test_check_oracles_respects_enable_flags() -> None:
    """Verify that final-report fields respect enable flags."""
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    specs = [
        OracleSpec(
            name="z_comm_only",
            op=SparsePauliOp.from_list([("Z", 1.0)]),
            hamiltonian=hamiltonian,
            enable_final_commutator_check=True,
            enable_variance_check=False,
        ),
        OracleSpec(
            name="z_var_only",
            op=SparsePauliOp.from_list([("Z", 1.0)]),
            hamiltonian=hamiltonian,
            enable_final_commutator_check=False,
            enable_variance_check=True,
        ),
    ]

    tester = SymmetryOracleTester(
        hamiltonian=hamiltonian,
        test_specs=specs,
        estimator=_ExactEstimator(),
    )

    report = tester.check_oracles(QuantumCircuit(1))

    assert report["z_comm_only"].commutator is not None
    assert report["z_comm_only"].variance is None

    assert report["z_var_only"].commutator is None
    assert report["z_var_only"].variance is not None
    assert report["z_var_only"].variance.variance == pytest.approx(0.0)


def test_optimize_resets_logs_and_loop_index_each_run() -> None:
    """Verify that repeated optimize() calls reset logs and loop indices."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    specs = [
        OracleSpec(
            name="z",
            op=SparsePauliOp.from_list([("Z", 1.0)]),
            hamiltonian=hamiltonian,
        )
    ]
    tester = SymmetryOracleTester(
        hamiltonian=hamiltonian,
        test_specs=specs,
        estimator=_ExactEstimator(),
    )

    tester.optimize(
        circuit_template=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=6),
        initial_point=np.asarray([0.2], dtype=float),
    )
    assert len(tester.logs) >= 1
    assert tester.logs[0].loop_index == 0

    tester.optimize(
        circuit_template=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=4),
        initial_point=np.asarray([0.5], dtype=float),
    )
    assert len(tester.logs) >= 1
    assert tester.logs[0].loop_index == 0


def test_check_oracles_returns_empty_report_for_empty_specs() -> None:
    """Verify that an empty test-spec configuration returns an empty report."""
    tester = SymmetryOracleTester(
        hamiltonian=SparsePauliOp.from_list([("I", 1.0)]),
        test_specs=[],
        estimator=_ExactEstimator(),
    )

    assert tester.check_oracles(QuantumCircuit(1)) == {}


def test_format_oracle_report_formats_values() -> None:
    """Verify formatter output for populated diagnostics with sigma-based status."""
    commutator_se = 1.2e-3
    variance_record = VarianceCheckRecord(
        exp_s=2.00021,
        se_s=6.1e-4,
        exp_s2=4.00102,
        se_s2=2.4e-3,
        variance=1.8e-4,
    )
    report = {
        "N": OracleCheckRecord(
            commutator=CommutatorCheckRecord(
                exp_i_h_s=0.0,
                abs_exp_i_h_s=0.0,
                standard_error=commutator_se,
            ),
            variance=variance_record,
        )
    }

    text = format_oracle_report(report)
    variance_se = variance_standard_error(
        variance_record.exp_s,
        variance_record.se_s,
        variance_record.se_s2,
    )
    variance_z = sigma_ratio(variance_record.variance, variance_se)
    expected_commutator = (
        "commutator: PASS "
        f"<[H,N]>={0.0:+.6e} "
        f"sigma={commutator_se:.3e} "
        f"z={sigma_ratio(0.0, commutator_se):.3f}"
    )
    expected_variance = (
        "variance: PASS "
        f"Var(A)={variance_record.variance:+.6e} "
        f"sigma={variance_se:.3e} "
        f"z={variance_z:.3f}"
    )

    assert "Final oracle report:" in text
    assert "- N:" in text
    assert expected_commutator in text
    assert expected_variance in text
    assert f"<A>={variance_record.exp_s:+.6f} +/- {variance_record.se_s:.3e}" in text
    assert f"<A^2>={variance_record.exp_s2:+.6f} +/- {variance_record.se_s2:.3e}" in text


def test_format_oracle_report_formats_fail_values() -> None:
    """Verify formatter emits FAIL when diagnostics exceed the 3σ threshold."""
    commutator_value = 1.5e-2
    commutator_se = 4.0e-3
    variance_record = VarianceCheckRecord(
        exp_s=0.0,
        se_s=1.0e-3,
        exp_s2=5.0e-2,
        se_s2=5.0e-3,
        variance=2.0e-2,
    )
    report = {
        "S^2": OracleCheckRecord(
            commutator=CommutatorCheckRecord(
                exp_i_h_s=commutator_value,
                abs_exp_i_h_s=abs(commutator_value),
                standard_error=commutator_se,
            ),
            variance=variance_record,
        )
    }

    text = format_oracle_report(report)
    variance_se = variance_standard_error(
        variance_record.exp_s,
        variance_record.se_s,
        variance_record.se_s2,
    )
    expected_commutator = (
        "commutator: FAIL "
        f"<[H,S^2]>={commutator_value:+.6e} "
        f"sigma={commutator_se:.3e} "
        f"z={sigma_ratio(commutator_value, commutator_se):.3f}"
    )
    expected_variance = (
        "variance: FAIL "
        f"Var(A)={variance_record.variance:+.6e} "
        f"sigma={variance_se:.3e} "
        f"z={sigma_ratio(variance_record.variance, variance_se):.3f}"
    )

    assert expected_commutator in text
    assert expected_variance in text
    assert f"<A>={variance_record.exp_s:+.6f} +/- {variance_record.se_s:.3e}" in text
    assert f"<A^2>={variance_record.exp_s2:+.6f} +/- {variance_record.se_s2:.3e}" in text


def test_format_oracle_report_formats_skipped_and_empty_cases() -> None:
    """Verify formatter output for skipped checks and empty reports."""
    skipped_text = format_oracle_report(
        {
            "S^2": OracleCheckRecord(
                commutator=None,
                variance=None,
            )
        }
    )
    empty_text = format_oracle_report({})

    assert "commutator: skipped" in skipped_text
    assert "variance: skipped" in skipped_text
    assert "- (no oracle checks configured)" in empty_text
