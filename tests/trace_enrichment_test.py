from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector

from sot.estimator import Estimator, ExpectationStats
from sot.oracles import TestSpec as OracleTestSpec
from sot.trace_enrichment import (
    enrich_step_results_with_commutators,
    evaluate_final_oracle_report_for_params,
)
from sot.workflow import StepResult


class _ExactEstimator(Estimator):
    def expectation_sparse_pauli_list_stats(
        self,
        circuit: QuantumCircuit,
        operators,
    ) -> list[ExpectationStats]:
        state = Statevector.from_instruction(circuit)
        return [
            ExpectationStats(
                exp=complex(state.expectation_value(operator)),
                standard_error=0.0,
            )
            for operator in operators
        ]


def _exact_estimator_builder(_seed: int) -> Estimator:
    return _ExactEstimator()


def test_enrich_step_results_with_commutators_uses_saved_parameter_values() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    symmetry = SparsePauliOp.from_list([("Z", 1.0)])
    test_specs = [OracleTestSpec(name="Z", op=symmetry, hamiltonian=hamiltonian)]
    steps = [
        StepResult(
            loop_index=0,
            objective_value=-0.5,
            parameter_values=np.asarray([0.1], dtype=float),
            i_h_s_values={"Z": None},
            i_h_s_standard_errors={"Z": None},
        ),
        StepResult(
            loop_index=1,
            objective_value=-0.7,
            parameter_values=np.asarray([0.3], dtype=float),
            i_h_s_values={"Z": None},
            i_h_s_standard_errors={"Z": None},
        ),
    ]

    enriched = enrich_step_results_with_commutators(
        steps,
        parameterized_circuit=circuit,
        parameters=[theta],
        hamiltonian=hamiltonian,
        test_specs=test_specs,
        estimator=_ExactEstimator(),
    )

    assert [step.loop_index for step in enriched] == [0, 1]
    assert [step.objective_value for step in enriched] == [-0.5, -0.7]
    for step in enriched:
        assert step.parameter_values.shape == (1,)
        assert step.i_h_s_values["Z"] == 0.0
        assert step.i_h_s_standard_errors["Z"] == 0.0


def test_evaluate_final_oracle_report_for_params_matches_exact_zero_commutator() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    symmetry = SparsePauliOp.from_list([("Z", 1.0)])
    test_specs = [OracleTestSpec(name="Z", op=symmetry, hamiltonian=hamiltonian)]

    report = evaluate_final_oracle_report_for_params(
        parameterized_circuit=circuit,
        parameters=[theta],
        parameter_values=np.asarray([0.4], dtype=float),
        hamiltonian=hamiltonian,
        test_specs=test_specs,
        estimator=_ExactEstimator(),
    )

    oracle = report["Z"]
    assert oracle.commutator is not None
    assert oracle.commutator.exp_i_h_s == 0.0
    assert oracle.commutator.standard_error == 0.0
    assert oracle.variance is not None
    assert oracle.variance.variance >= 0.0


def test_enrich_step_results_with_commutators_supports_parallel_workers() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    symmetry = SparsePauliOp.from_list([("Z", 1.0)])
    test_specs = [OracleTestSpec(name="Z", op=symmetry, hamiltonian=hamiltonian)]
    steps = [
        StepResult(
            loop_index=index,
            objective_value=-0.1 * index,
            parameter_values=np.asarray([0.1 * index], dtype=float),
            i_h_s_values={"Z": None},
            i_h_s_standard_errors={"Z": None},
        )
        for index in range(4)
    ]

    enriched = enrich_step_results_with_commutators(
        steps,
        parameterized_circuit=circuit,
        parameters=[theta],
        hamiltonian=hamiltonian,
        test_specs=test_specs,
        estimator=_ExactEstimator(),
        parallel_processes=2,
        estimator_builder=_exact_estimator_builder,
        seed=41,
    )

    assert [step.loop_index for step in enriched] == [0, 1, 2, 3]
    for step in enriched:
        assert step.i_h_s_values["Z"] == 0.0
        assert step.i_h_s_standard_errors["Z"] == 0.0
