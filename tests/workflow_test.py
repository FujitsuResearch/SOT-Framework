from __future__ import annotations

from typing import Sequence

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_algorithms.optimizers import COBYLA

from sot.estimator import Estimator, ExpectationStats
from sot.estimators.naive import NaivePauliEstimator
from sot.estimators.simulate import SimulatePauliEstimator
from sot.oracles import TestSpec as OracleSpec
from sot.problem import ProblemSpec
from sot.workflow import VqaWorkflow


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
def test_vqa_workflow_end_to_end_matches_statevector_reference() -> None:
    """Verify end-to-end workflow output against exact statevector references."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)

    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    problem_spec = ProblemSpec(
        hamiltonian=hamiltonian,
        test_specs=[
            OracleSpec(
                name="z_symmetry",
                op=SparsePauliOp.from_list([("Z", 1.0)]),
                hamiltonian=hamiltonian,
            )
        ],
    )

    workflow = VqaWorkflow(
        problem_spec=problem_spec,
        circuit=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=20),
        estimator=_ExactEstimator(),
        initial_parameter_values=np.asarray([0.2], dtype=float),
    )

    result = workflow.run()

    assert result.objective_value <= -0.95
    assert result.optimized_params.shape == (1,)
    assert len(result.step_results) >= 1
    assert result.step_results[0].loop_index == 0

    reference_state = Statevector.from_instruction(result.final_circuit)
    reference_ev = float(np.real_if_close(reference_state.expectation_value(hamiltonian)))
    assert result.objective_value == pytest.approx(reference_ev)

    oracle = result.final_oracle_report["z_symmetry"]
    assert oracle.commutator is not None
    assert oracle.commutator.exp_i_h_s == pytest.approx(0.0)
    assert oracle.variance is not None
    assert oracle.variance.variance == pytest.approx(0.0, abs=1e-5)


def test_vqa_workflow_runs_with_transpile_options() -> None:
    """Verify that the workflow runs with transpile options."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.ry(theta, 0)
    circuit.rz(theta, 0)

    hamiltonian = SparsePauliOp.from_list([("I", 1.0)])
    workflow = VqaWorkflow(
        problem_spec=ProblemSpec(hamiltonian=hamiltonian, test_specs=[]),
        circuit=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=5),
        estimator=_ExactEstimator(),
        initial_parameter_values=np.asarray([0.0], dtype=float),
        transpile_options={"optimization_level": 1},
    )

    result = workflow.run()
    assert result.objective_value == pytest.approx(1.0)
    assert result.final_circuit.num_qubits == 1


def test_vqa_workflow_validates_parameters_length() -> None:
    """Verify that the workflow rejects parameter-order length mismatches."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.ry(theta, 0)

    workflow = VqaWorkflow(
        problem_spec=ProblemSpec(
            hamiltonian=SparsePauliOp.from_list([("I", 1.0)]),
            test_specs=[],
        ),
        circuit=circuit,
        parameters=[],
        optimizer=COBYLA(maxiter=2),
        estimator=_ExactEstimator(),
        initial_parameter_values=np.asarray([], dtype=float),
    )

    with pytest.raises(ValueError, match="parameters length"):
        workflow.run()


def test_vqa_workflow_validates_initial_parameter_shape() -> None:
    """Verify that the workflow rejects invalid initial-parameter shapes."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.ry(theta, 0)

    workflow = VqaWorkflow(
        problem_spec=ProblemSpec(
            hamiltonian=SparsePauliOp.from_list([("I", 1.0)]),
            test_specs=[],
        ),
        circuit=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=2),
        estimator=_ExactEstimator(),
        initial_parameter_values=np.asarray([0.0, 1.0], dtype=float),
    )

    with pytest.raises(ValueError, match="initial_parameter_values"):
        workflow.run()


def test_vqa_workflow_with_simulate_estimator_matches_statevector_reference() -> None:
    """Verify SimulatePauliEstimator workflow outputs against exact statevector values."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    circuit = QuantumCircuit(2)
    circuit.ry(theta, 0)
    circuit.rx(phi, 1)
    circuit.cx(0, 1)

    hamiltonian = SparsePauliOp.from_list([("ZI", 0.7), ("IZ", -0.2), ("XX", 0.3)])
    probe = SparsePauliOp.from_list([("ZZ", 1.0)])
    workflow = VqaWorkflow(
        problem_spec=ProblemSpec(
            hamiltonian=hamiltonian,
            test_specs=[
                OracleSpec(
                    name="z0",
                    op=probe,
                    hamiltonian=hamiltonian,
                )
            ],
        ),
        circuit=circuit,
        parameters=[theta, phi],
        optimizer=COBYLA(maxiter=6),
        estimator=SimulatePauliEstimator(shots=80_000, seed=321),
        initial_parameter_values=np.asarray([0.2, -0.1], dtype=float),
    )

    result = workflow.run()
    sv = Statevector.from_instruction(result.final_circuit)

    exact_obj = float(np.real_if_close(sv.expectation_value(hamiltonian)))
    assert abs(result.objective_value - exact_obj) <= 3e-2

    oracle = result.final_oracle_report["z0"]
    assert oracle.commutator is not None
    assert oracle.variance is not None

    exact_i_comm = float(
        np.real(sv.expectation_value((hamiltonian @ probe - probe @ hamiltonian).simplify()))
    )
    assert abs(oracle.commutator.exp_i_h_s - exact_i_comm) <= (
        4.0 * oracle.commutator.standard_error + 1e-2
    )

    exact_exp_s = float(np.real_if_close(sv.expectation_value(probe)))
    exact_exp_s2 = float(np.real_if_close(sv.expectation_value((probe @ probe).simplify())))
    exact_var = exact_exp_s2 - exact_exp_s**2
    assert abs(oracle.variance.variance - exact_var) <= (
        4.0
        * np.sqrt(
            oracle.variance.se_s2**2
            + (2.0 * abs(oracle.variance.exp_s) * oracle.variance.se_s) ** 2
        )
        + 1e-2
    )


def test_vqa_workflow_run_callback_receives_each_step_result() -> None:
    """Verify run(callback=...) receives all per-step raw commutator records."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])

    workflow = VqaWorkflow(
        problem_spec=ProblemSpec(
            hamiltonian=hamiltonian,
            test_specs=[
                OracleSpec(
                    name="z",
                    op=SparsePauliOp.from_list([("Z", 1.0)]),
                    hamiltonian=hamiltonian,
                )
            ],
        ),
        circuit=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=6),
        estimator=_ExactEstimator(),
        initial_parameter_values=np.asarray([0.1], dtype=float),
    )

    callback_steps = []
    result = workflow.run(callback=callback_steps.append)

    assert len(callback_steps) == len(result.step_results)
    assert len(callback_steps) >= 1
    assert callback_steps[0].loop_index == 0
    assert "z" in callback_steps[0].i_h_s_values
    assert "z" in callback_steps[0].i_h_s_standard_errors
    assert callback_steps[0].i_h_s_standard_errors["z"] is not None
    assert callback_steps == result.step_results


def test_vqa_workflow_accepts_parallel_estimator() -> None:
    """Verify workflow accepts a parallel estimator instance directly."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])

    workflow = VqaWorkflow(
        problem_spec=ProblemSpec(hamiltonian=hamiltonian, test_specs=[]),
        circuit=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=2),
        estimator=NaivePauliEstimator(shots=200, seed=3, parallel_processes=2),
        initial_parameter_values=np.asarray([0.1], dtype=float),
    )

    result = workflow.run()

    assert np.isfinite(result.objective_value)


def test_vqa_workflow_rejects_invalid_estimator() -> None:
    """Verify estimator must be an Estimator instance."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)
    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])

    with pytest.raises(TypeError, match="estimator must be an Estimator instance"):
        VqaWorkflow(
            problem_spec=ProblemSpec(hamiltonian=hamiltonian, test_specs=[]),
            circuit=circuit,
            parameters=[theta],
            optimizer=COBYLA(maxiter=2),
            estimator=object(),  # type: ignore[arg-type]
            initial_parameter_values=np.asarray([0.1], dtype=float),
        )
