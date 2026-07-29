from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_algorithms.optimizers import COBYLA

from sot.estimator import Estimator, ExpectationStats
from sot.experiment_runner import (
    InitialPointCandidate,
    enrich_best_result,
    run_multistart,
)
from sot.oracles import TestSpec as OracleTestSpec
from sot.problem import ProblemSpec
from sot.workflow import VqaWorkflow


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


def test_run_multistart_selects_lowest_energy_run() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    problem_spec = ProblemSpec(
        hamiltonian=hamiltonian,
        test_specs=[OracleTestSpec(name="Z", op=hamiltonian, hamiltonian=hamiltonian)],
    )
    candidates = [
        InitialPointCandidate(
            run_id=0,
            initialization_seed=11,
            initial_parameter_values=np.asarray([0.0], dtype=float),
        ),
        InitialPointCandidate(
            run_id=1,
            initialization_seed=12,
            initial_parameter_values=np.asarray([2.0], dtype=float),
        ),
    ]

    def _build_workflow(initial_values: np.ndarray, _seed: int) -> VqaWorkflow:
        return VqaWorkflow(
            problem_spec=problem_spec,
            circuit=circuit,
            parameters=[theta],
            optimizer=COBYLA(maxiter=5, rhobeg=0.3, tol=1e-3),
            estimator=_ExactEstimator(),
            initial_parameter_values=initial_values,
        )

    selection = run_multistart(candidates, _build_workflow)

    assert len(selection.runs) == 2
    assert selection.best_summary.objective_value == min(
        summary.objective_value for summary in selection.runs
    )
    assert selection.best_result.objective_value == selection.best_summary.objective_value


def test_enrich_best_result_recomputes_step_and_final_oracle_diagnostics() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    test_specs = [OracleTestSpec(name="Z", op=hamiltonian, hamiltonian=hamiltonian)]
    problem_spec = ProblemSpec(hamiltonian=hamiltonian, test_specs=test_specs)
    candidates = [
        InitialPointCandidate(
            run_id=0,
            initialization_seed=21,
            initial_parameter_values=np.asarray([0.2], dtype=float),
        )
    ]

    def _build_workflow(initial_values: np.ndarray, _seed: int) -> VqaWorkflow:
        return VqaWorkflow(
            problem_spec=problem_spec,
            circuit=circuit,
            parameters=[theta],
            optimizer=COBYLA(maxiter=4, rhobeg=0.2, tol=1e-3),
            estimator=_ExactEstimator(),
            initial_parameter_values=initial_values,
        )

    selection = run_multistart(candidates, _build_workflow)
    enriched = enrich_best_result(
        selection,
        parameters=[theta],
        test_specs=test_specs,
        estimator=_ExactEstimator(),
    )

    assert len(enriched.step_results) == len(selection.best_result.step_results)
    for step in enriched.step_results:
        assert step.i_h_s_values["Z"] == 0.0
        assert step.i_h_s_standard_errors["Z"] == 0.0
    assert enriched.final_oracle_report["Z"].commutator is not None
    assert enriched.final_oracle_report["Z"].commutator.exp_i_h_s == 0.0
