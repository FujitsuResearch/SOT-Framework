from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.parameter import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.optimizers import Optimizer, OptimizerResult

from .estimator import Estimator
from .oracles import (
    OracleCheckRecord,
    OptimizationStepRecord,
    SymmetryOracleTester,
)
from .problem import ProblemSpec


@dataclass
class StepResult:
    """Per-evaluation record of optimization and symmetry diagnostics.

    Attributes:
        loop_index: 0-based loop index (0 for the first objective evaluation).
        objective_value: Measured objective value for this evaluation.
        parameter_values: Optimizer parameter vector used for this evaluation.
        i_h_s_values: ``<[H,S]>`` values keyed by oracle operator name.
            ``None`` indicates the commutator check was skipped for that step.
        i_h_s_standard_errors: Standard errors for ``<[H,S]>`` keyed by oracle
            operator name. ``None`` indicates the commutator check was skipped
            for that step.
    """

    loop_index: int
    objective_value: float
    parameter_values: NDArray[np.float64]
    i_h_s_values: dict[str, float | None]
    i_h_s_standard_errors: dict[str, float | None]


@dataclass
class VqaWorkflowResult:
    """Aggregated output of one VQA optimization run.

    This object is the main return type of :meth:`VqaWorkflow.run`.
    It contains both optimization artifacts and post-optimization oracle checks.

    Attributes:
        hamiltonian: Cost Hamiltonian used as the optimization objective.
        optimizer_result: Raw optimizer result from ``qiskit_algorithms``.
        objective_value: Final objective value reported by the optimizer.
        optimized_params: Final optimized parameter vector returned by optimizer.
        parameterized_circuit: Parameterized ansatz circuit used for optimization
            before binding final parameter values.
        final_circuit: Ansatz circuit bound to the final optimized parameters.
        step_results: Per-evaluation records containing objective value and
            ``<[H,S]>`` values with their standard errors.
            ``None`` denotes skipped commutator checks.
        final_oracle_report: Oracle diagnostics for each configured test
            operator measured on the final circuit.
    """

    hamiltonian: SparsePauliOp
    optimizer_result: OptimizerResult
    objective_value: float
    optimized_params: NDArray[np.float64]
    parameterized_circuit: QuantumCircuit
    final_circuit: QuantumCircuit
    step_results: list[StepResult]
    final_oracle_report: dict[str, OracleCheckRecord]


class VqaWorkflow:
    """Orchestrates a complete VQA loop from pre-built ingredients.

    The workflow assumes all domain-specific construction is already done:
    problem mapping, ansatz construction, and optimizer selection.
    It then performs:
    1) optional transpilation,
    2) variational optimization,
    3) oracle checks on the final circuit,
    4) return structured run artifacts.
    """

    def __init__(
        self,
        problem_spec: ProblemSpec,
        circuit: QuantumCircuit,
        parameters: list[Parameter],
        optimizer: Optimizer,
        estimator: Estimator,
        initial_parameter_values: NDArray[np.float64] | None = None,
        transpile_options: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a VQA workflow with pre-built components.

        Args:
            problem_spec: Problem specification including Hamiltonian and
                symmetry-test operators.
            circuit: Parameterized ansatz circuit used in optimization.
            parameters: Parameter order expected by the optimizer vector.
            optimizer: Classical optimizer implementing ``minimize``.
            estimator: Estimator instance used for expectation evaluation.
            initial_parameter_values: Initial parameter vector for optimization.
            transpile_options: Optional keyword arguments passed directly to
                ``qiskit.transpile`` via ``transpile(circuit, **options)``.
        """
        self.problem_spec = problem_spec
        self.circuit = circuit
        self.parameters = parameters
        self.optimizer = optimizer
        if initial_parameter_values is None:
            raise ValueError("initial_parameter_values must be provided.")
        self.initial_parameter_values = np.asarray(initial_parameter_values, dtype=float)
        if not isinstance(estimator, Estimator):
            raise TypeError("estimator must be an Estimator instance.")
        self.estimator = estimator
        self.transpile_options = transpile_options

    def run(
        self,
        callback: Callable[[StepResult], None] | None = None,
    ) -> VqaWorkflowResult:
        """Execute optimization and return a structured VQA result.

        The method optionally transpiles the circuit, runs optimization through
        :class:`sot.oracles.SymmetryOracleTester`, binds the optimized
        parameters, performs final oracle checks, and converts internal logs to
        workflow-level step records.

        Args:
            callback: Optional function called at each objective evaluation
                with the workflow-level step record.

        Returns:
            VqaWorkflowResult: Full run artifacts including optimizer result,
            final bound circuit, and oracle diagnostics.
        """
        spec = self.problem_spec
        circuit = self.circuit
        parameters = self.parameters
        estimator = self.estimator

        if self.transpile_options is not None:
            circuit = transpile(circuit, **self.transpile_options)

        tester = SymmetryOracleTester(
            hamiltonian=spec.hamiltonian,
            test_specs=spec.test_specs,
            estimator=estimator,
        )

        optimizer = self.optimizer
        x0 = self.initial_parameter_values
        if len(parameters) != circuit.num_parameters:
            raise ValueError(
                "parameters length must match circuit.num_parameters."
            )
        if x0.shape != (len(parameters),):
            raise ValueError(
                "initial_parameter_values must be a 1D vector of length len(parameters)."
            )

        step_results: list[StepResult] = []

        def _on_step(step_record: OptimizationStepRecord) -> None:
            step = StepResult(
                loop_index=step_record.loop_index,
                objective_value=step_record.objective_value,
                parameter_values=np.asarray(step_record.parameter_values, dtype=float).copy(),
                i_h_s_values=dict(step_record.i_h_s_values),
                i_h_s_standard_errors=dict(step_record.i_h_s_standard_errors),
            )
            step_results.append(step)
            if callback is not None:
                callback(step)

        opt_result = tester.optimize(
            circuit,
            parameters,
            optimizer,
            x0,
            callback=_on_step,
        )
        objective_value = opt_result.fun

        opt_params = np.asarray(opt_result.x, dtype=float)
        final_circuit = circuit.assign_parameters(dict(zip(parameters, opt_params)))
        final_oracle_report = tester.check_oracles(final_circuit)

        return VqaWorkflowResult(
            hamiltonian=spec.hamiltonian,
            optimizer_result=opt_result,
            objective_value=objective_value,
            optimized_params=opt_params,
            parameterized_circuit=circuit,
            final_circuit=final_circuit,
            step_results=step_results,
            final_oracle_report=final_oracle_report,
        )
