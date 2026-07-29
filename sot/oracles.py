from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from typing import Callable, Mapping

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.circuit.parameter import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.optimizers import Optimizer, OptimizerResult

from .estimator import CommutatorIStats, Estimator, VarianceStats


def commutator_passes_se_threshold(
    exp_i_h_s: float,
    standard_error: float,
    sigma_multiplier: float = 3.0,
) -> bool:
    """Default commutator pass criterion based on uncertainty.

    Args:
        exp_i_h_s: Estimated commutator expectation ``<[H,S]>``.
        standard_error: Standard error of ``exp_i_h_s``.
        sigma_multiplier: Acceptance multiplier on standard error.

    Returns:
        bool: ``True`` when ``|exp_i_h_s| < sigma_multiplier * standard_error``.
    """
    return abs(exp_i_h_s) < sigma_multiplier * standard_error


def sigma_ratio(
    value: float,
    standard_error: float,
) -> float:
    """Return ``|value| / standard_error`` with explicit zero-error handling."""
    if standard_error == 0.0:
        return 0.0 if value == 0.0 else float("inf")
    return abs(value) / standard_error


def variance_standard_error(
    exp_s: float,
    se_s: float,
    se_s2: float,
) -> float:
    """Return propagated standard error for ``Var(S) = <S^2> - <S>^2``."""
    return float(np.sqrt(se_s2**2 + (2.0 * abs(exp_s) * se_s) ** 2))


def variance_passes_se_threshold(
    variance: float,
    exp_s: float,
    se_s: float,
    se_s2: float,
    sigma_multiplier: float = 3.0,
) -> bool:
    """Return ``True`` when variance is within ``sigma_multiplier`` standard errors."""
    return sigma_ratio(variance, variance_standard_error(exp_s, se_s, se_s2)) < sigma_multiplier


@dataclass
class TestSpec:
    """Describes one oracle operator checked during/after optimization.

    Attributes:
        name: Human-readable label for reporting.
        op: Operator to evaluate (for example, particle number or spin).
        symmetry_check_policy: Predicate called as ``policy(loop_index)`` where
            ``loop_index`` is the 0-based loop index.
            If ``True``, per-iteration commutator checks are measured for this
            operator. If ``False``, checks are skipped for that iteration.
        enable_final_commutator_check: If ``True``, include this operator in
            final commutator diagnostics inside
            :meth:`SymmetryOracleTester.check_oracles`.
        enable_variance_check: If ``True``, include this operator in final
            variance diagnostics inside :meth:`SymmetryOracleTester.check_oracles`.
    """

    name: str
    op: SparsePauliOp
    hamiltonian: InitVar[SparsePauliOp]
    symmetry_check_policy: Callable[[int], bool] = field(
        default=lambda _loop_index: True,
        repr=False,
        compare=False,
    )
    enable_final_commutator_check: bool = True
    enable_variance_check: bool = True
    numerical_commutativity_atol: InitVar[float] = 1e-8

    def __post_init__(
        self,
        hamiltonian: SparsePauliOp,
        numerical_commutativity_atol: float,
    ) -> None:
        """Validate commutativity against the Hamiltonian at construction time."""
        comm = (hamiltonian @ self.op - self.op @ hamiltonian).simplify()
        coeffs = np.asarray(comm.coeffs, dtype=np.complex128)
        if not np.allclose(np.abs(coeffs).sum(), 0.0, atol=numerical_commutativity_atol):
            raise ValueError(
                f"TestSpec '{self.name}' must commute with the Hamiltonian."
            )


@dataclass
class OptimizationStepRecord:
    """One optimization-loop snapshot passed to callbacks.

    ``loop_index`` is the 0-based loop index (0 for the first evaluation).
    """

    loop_index: int
    objective_value: float
    parameter_values: NDArray[np.float64]
    i_h_s_values: dict[str, float | None]
    i_h_s_standard_errors: dict[str, float | None]


@dataclass
class CommutatorCheckRecord:
    """Final commutator-check diagnostics for one test operator.

    Attributes:
        exp_i_h_s: Estimated ``<[H,S]>`` value for ``S``.
        abs_exp_i_h_s: Absolute value ``|exp_i_h_s|`` used for reporting.
        standard_error: Standard error associated with ``exp_i_h_s``.
    """

    exp_i_h_s: float
    abs_exp_i_h_s: float
    standard_error: float


@dataclass
class VarianceCheckRecord:
    """Final variance diagnostics for one test operator.

    Attributes:
        exp_s: Estimated expectation value ``<S>``.
        se_s: Standard error associated with ``<S>``.
        exp_s2: Estimated expectation value ``<S^2>``.
        se_s2: Standard error associated with ``<S^2>``.
        variance: Estimated variance ``Var(S) = <S^2> - <S>^2``.
    """

    exp_s: float
    se_s: float
    exp_s2: float
    se_s2: float
    variance: float


@dataclass
class OracleCheckRecord:
    """Final oracle-check result for one test operator.

    Attributes:
        commutator: Commutator diagnostics, or ``None`` when final commutator
            checks are disabled by ``TestSpec.enable_final_commutator_check``.
        variance: Variance diagnostics, or ``None`` when final variance checks
            are disabled by ``TestSpec.enable_variance_check``.
    """

    commutator: CommutatorCheckRecord | None = None
    variance: VarianceCheckRecord | None = None


class SymmetryOracleTester:
    """Runs optimization objective evaluations and symmetry-oracle checks.

    This class encapsulates how objective values are measured from circuits and
    how oracle diagnostics are computed for configured test operators.
    """

    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        test_specs: list[TestSpec],
        estimator: Estimator,
    ) -> None:
        """Create a tester bound to one Hamiltonian and estimator backend.

        Args:
            hamiltonian: Objective Hamiltonian used in optimization.
            test_specs: Oracle operators to report during and after optimization.
            estimator: Estimator implementation used for expectation evaluation.
        """
        self.hamiltonian = hamiltonian
        self.test_specs = test_specs
        self.logs: list[OptimizationStepRecord] = []
        self._eval_counter = 0
        self._meas = estimator

    def _create_objective(
        self,
        circuit_template: QuantumCircuit,
        parameters: list[Parameter],
        callback: Callable[[OptimizationStepRecord], None] | None = None,
    ) -> Callable[[NDArray[np.float64]], float]:
        """Build the scalar objective function consumed by the optimizer.

        The generated function binds optimizer parameters to circuit parameters,
        measures objective and optional commutator diagnostics, stores per-step
        logs, and forwards the step record to ``callback`` when provided.

        Args:
            circuit_template: Parameterized circuit used as evaluation template.
            parameters: Parameter order aligned with optimizer vectors.
            callback: Optional per-evaluation callback.

        Returns:
            Callable[[NDArray[np.float64]], float]: Objective callable for
            ``optimizer.minimize``.
        """
        def objective(param_values: NDArray[np.float64]) -> float:
            """Evaluate objective value for one optimizer parameter vector."""
            loop_index = self._eval_counter
            self._eval_counter += 1
            bind_map = dict(zip(parameters, param_values))
            circuit = circuit_template.assign_parameters(bind_map, inplace=False)

            active_indices = [
                idx
                for idx, spec in enumerate(self.test_specs)
                if bool(spec.symmetry_check_policy(loop_index))
            ]
            objective_stats = self._meas.expectation_sparse_pauli_list_stats(
                circuit, [self.hamiltonian]
            )[0]
            comm_results = self._meas.commutator_i_stats(
                circuit,
                self.hamiltonian,
                [self.test_specs[idx].op for idx in active_indices],
            )
            objective_value = float(np.real_if_close(objective_stats.exp))
            step_i_h_s_values = {spec.name: None for spec in self.test_specs}
            step_i_h_s_standard_errors = {spec.name: None for spec in self.test_specs}

            for idx, comm_stats in zip(active_indices, comm_results):
                spec = self.test_specs[idx]
                step_i_h_s_values[spec.name] = comm_stats.exp_i_h_s
                step_i_h_s_standard_errors[spec.name] = comm_stats.standard_error

            step_record = OptimizationStepRecord(
                loop_index=loop_index,
                objective_value=objective_value,
                parameter_values=np.asarray(param_values, dtype=float).copy(),
                i_h_s_values=step_i_h_s_values,
                i_h_s_standard_errors=step_i_h_s_standard_errors,
            )
            self.logs.append(step_record)

            if callback is not None:
                callback(step_record)

            return objective_value

        return objective

    def optimize(
        self,
        circuit_template: QuantumCircuit,
        parameters: list[Parameter],
        optimizer: Optimizer,
        initial_point: NDArray[np.float64],
        callback: Callable[[OptimizationStepRecord], None] | None = None,
    ) -> OptimizerResult:
        """Run classical optimization on the variational objective.

        Args:
            circuit_template: Parameterized ansatz circuit.
            parameters: Parameter order matching the optimizer vector.
            optimizer: Classical optimizer implementing ``minimize``.
            initial_point: Initial parameter vector.
            callback: Optional function called at each objective evaluation with
                per-step objective/commutator data.

        Returns:
            OptimizerResult: Raw optimizer output from ``qiskit_algorithms``.
        """
        self._eval_counter = 0
        self.logs = []
        objective = self._create_objective(
            circuit_template,
            parameters,
            callback=callback,
        )
        return optimizer.minimize(objective, initial_point)

    def check_oracles(
        self,
        circuit: QuantumCircuit,
    ) -> dict[str, OracleCheckRecord]:
        """Evaluate configured oracle diagnostics on a bound circuit.

        Args:
            circuit: Fully bound circuit to evaluate.

        Returns:
            dict[str, OracleCheckRecord]: Report keyed by operator name.
        """
        report: dict[str, OracleCheckRecord] = {}

        comm_specs = [
            spec for spec in self.test_specs if spec.enable_final_commutator_check
        ]
        comm_results: list[CommutatorIStats] = []
        if comm_specs:
            comm_results = self._meas.commutator_i_stats(
                circuit,
                self.hamiltonian,
                [spec.op for spec in comm_specs],
            )
        comm_map = {spec.name: comm_results[idx] for idx, spec in enumerate(comm_specs)}
        variance_specs = [spec for spec in self.test_specs if spec.enable_variance_check]
        variance_results: list[VarianceStats] = []
        if variance_specs:
            variance_results = self._meas.variance_stats(
                circuit, [spec.op for spec in variance_specs]
            )
        variance_map = {
            spec.name: variance_results[idx] for idx, spec in enumerate(variance_specs)
        }

        for spec in self.test_specs:
            item = OracleCheckRecord()

            if spec.enable_final_commutator_check:
                comm_stats = comm_map[spec.name]
                item.commutator = CommutatorCheckRecord(
                    exp_i_h_s=comm_stats.exp_i_h_s,
                    abs_exp_i_h_s=float(abs(comm_stats.exp_i_h_s)),
                    standard_error=comm_stats.standard_error,
                )

            if spec.enable_variance_check:
                variance_stats = variance_map[spec.name]
                item.variance = VarianceCheckRecord(
                    exp_s=variance_stats.exp_s,
                    se_s=variance_stats.se_s,
                    exp_s2=variance_stats.exp_s2,
                    se_s2=variance_stats.se_s2,
                    variance=variance_stats.variance,
                )

            report[spec.name] = item

        return report


def format_oracle_report(
    report: Mapping[str, OracleCheckRecord],
    sigma_multiplier: float = 3.0,
) -> str:
    """Format oracle diagnostics into a notebook-friendly multi-line string.

    Args:
        report: Oracle report keyed by test name.
        sigma_multiplier: Multiplier used for PASS/FAIL display against
            measurement standard errors.

    Returns:
        str: Human-readable report text.
    """
    lines = ["Final oracle report:"]
    if not report:
        lines.append("- (no oracle checks configured)")
        return "\n".join(lines)

    for name, item in report.items():
        lines.append(f"- {name}:")

        if item.commutator is None:
            lines.append("  commutator: skipped")
        else:
            comm_pass = commutator_passes_se_threshold(
                item.commutator.exp_i_h_s,
                item.commutator.standard_error,
                sigma_multiplier=sigma_multiplier,
            )
            comm_z = sigma_ratio(
                item.commutator.exp_i_h_s,
                item.commutator.standard_error,
            )
            lines.append(
                "  commutator: "
                f"{'PASS' if comm_pass else 'FAIL'} "
                f"<[H,{name}]>={item.commutator.exp_i_h_s:+.6e} "
                f"sigma={item.commutator.standard_error:.3e} "
                f"z={comm_z:.3f}"
            )

        if item.variance is None:
            lines.append("  variance: skipped")
        else:
            variance_se = variance_standard_error(
                item.variance.exp_s,
                item.variance.se_s,
                item.variance.se_s2,
            )
            variance_pass = variance_passes_se_threshold(
                item.variance.variance,
                item.variance.exp_s,
                item.variance.se_s,
                item.variance.se_s2,
                sigma_multiplier=sigma_multiplier,
            )
            variance_z = sigma_ratio(item.variance.variance, variance_se)
            lines.append(
                "  variance: "
                f"{'PASS' if variance_pass else 'FAIL'} "
                f"Var(A)={item.variance.variance:+.6e} "
                f"sigma={variance_se:.3e} "
                f"z={variance_z:.3f}, "
                f"<A>={item.variance.exp_s:+.6f} +/- {item.variance.se_s:.3e}, "
                f"<A^2>={item.variance.exp_s2:+.6f} +/- {item.variance.se_s2:.3e}"
            )

    return "\n".join(lines)
