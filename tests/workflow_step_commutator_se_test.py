from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.optimizers import COBYLA

from sot.estimators.simulate import SimulatePauliEstimator
from sot.oracles import TestSpec as OracleTestSpec
from sot.problem import ProblemSpec
from sot.workflow import VqaWorkflow


def test_step_results_include_commutator_standard_errors() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta, 0)

    hamiltonian = SparsePauliOp.from_list([("Z", 1.0)])
    symmetry = SparsePauliOp.from_list([("Z", 1.0)])
    problem_spec = ProblemSpec(
        hamiltonian=hamiltonian,
        test_specs=[OracleTestSpec(name="Z", op=symmetry, hamiltonian=hamiltonian)],
    )

    workflow = VqaWorkflow(
        problem_spec=problem_spec,
        circuit=circuit,
        parameters=[theta],
        optimizer=COBYLA(maxiter=5, rhobeg=0.2, tol=1e-3),
        estimator=SimulatePauliEstimator(shots=500, seed=3),
        initial_parameter_values=np.array([0.1]),
        transpile_options=None,
    )

    result = workflow.run()
    assert result.step_results
    for step in result.step_results:
        assert step.parameter_values.shape == (1,)
        assert "Z" in step.i_h_s_values
        assert "Z" in step.i_h_s_standard_errors
        assert step.i_h_s_values["Z"] is not None
        assert step.i_h_s_standard_errors["Z"] is not None
        assert step.i_h_s_standard_errors["Z"] >= 0.0
