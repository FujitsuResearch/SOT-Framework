from __future__ import annotations

import base64
from collections import deque
from functools import partial
import io
import json
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence, cast

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.optimizers import COBYLA, SPSA, Optimizer
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.problems import ElectronicStructureProblem
from qiskit_nature.second_q.properties import AngularMomentum, ParticleNumber
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

if TYPE_CHECKING:
    from sot.estimators.naive import NaivePauliEstimator
    from sot.oracles import TestSpec
    from sot.problem import ProblemSpec
    from sot.workflow import StepResult


@dataclass(frozen=True)
class MolecularContext:
    problem: ElectronicStructureProblem
    mapper: JordanWignerMapper
    h_q: SparsePauliOp
    pn_q: SparsePauliOp
    s2_q: SparsePauliOp


@dataclass(frozen=True)
class ExperimentCommonParams:
    seed: int = 24
    atom_str: str = "H 0 0 0; H 0 0 0.735"
    basis: str = "sto3g"
    active_electrons: int = 2
    active_spatial_orbitals: int = 2
    shots: int = 10_000
    initial_span: tuple[float, float] = (-0.01, 0.01)
    variance_tol: float = 1e-2
    optimizer_name: str = "COBYLA"
    optimizer_maxiter: int = 300
    optimizer_rhobeg: float = 0.2
    optimizer_tol: float = 1e-3
    spsa_termination_window: int = 20
    spsa_termination_slope_tol: float = 1.0e-4
    parallel_processes: int = max(1, os.cpu_count() or 1)
    basis_gates: list[str] = field(default_factory=lambda: ["cx", "rz", "sx"])
    hc_sigma_multiplier: float = 3.0
    hc_fixed_threshold: float = 2.0e-2
    fixed_hc_pass_policy: Callable[[float, float], bool] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "fixed_hc_pass_policy",
            make_fixed_hc_pass_policy(self.hc_fixed_threshold),
        )


@dataclass(frozen=True)
class HeExperimentConfig:
    rotation_blocks: tuple[str, ...]
    entanglement_blocks: str
    entanglement: str
    reps: int
    skip_final_rotation_layer: bool
    initial_span: tuple[float, float]
    num_initializations: int
    optimizer_name: str
    optimizer_maxiter: int
    spsa_termination_window: int
    spsa_termination_slope_tol: float


@dataclass(frozen=True)
class UccsdExperimentConfig:
    initial_span: tuple[float, float]
    num_initializations: int
    optimizer_name: str
    optimizer_maxiter: int
    spsa_termination_window: int
    spsa_termination_slope_tol: float


@dataclass(frozen=True)
class NamedOperatorScanRuntime:
    parameterized_circuit: QuantumCircuit
    parameters: tuple[Parameter, ...]
    base_payload: dict[str, Any]
    partial_result_saver: Callable[..., None]
    optimize_one_start: Callable[[int], dict[str, Any]]
    optimize_one_refinement: Callable[[tuple[int, list[float]]], dict[str, Any]]
    evaluate_perturbed: Callable[[tuple[int, list[float]]], dict[str, Any]]


@dataclass(frozen=True)
class CorrelationScanExperiment:
    result_path: Path
    experiment_name: str
    run_label: str
    title_prefix: str
    file_stem: str
    params: ExperimentCommonParams
    num_starts: int = 1_000
    num_perturbations: int = 1_000
    num_refine_restarts: int = 1_000
    perturb_radius_min: float = 0.01
    perturb_radius_max: float = 1.0
    refine_radius_min: float = 0.01
    refine_radius_max: float = 0.1
    initial_span: tuple[float, float] = (-0.8, 0.8)
    rotation_blocks: tuple[str, ...] = ("ry", "rz")
    entanglement_blocks: str = "cx"
    entanglement: str = "full"
    ansatz_reps: int = 3
    skip_final_rotation_layer: bool = False

    @property
    def worker_processes(self) -> int:
        return compute_worker_processes(
            self.params.parallel_processes,
            self.num_perturbations,
        )

    @property
    def perturb_seed(self) -> int:
        return int(self.params.seed + 50_000)

    @property
    def refine_seed(self) -> int:
        return int(self.params.seed + 60_000)

    def build_ansatz(self, num_qubits: int) -> tuple[QuantumCircuit, tuple[Parameter, ...]]:
        ansatz = TwoLocal(
            num_qubits=num_qubits,
            rotation_blocks=list(self.rotation_blocks),
            entanglement_blocks=self.entanglement_blocks,
            entanglement=self.entanglement,
            reps=self.ansatz_reps,
            skip_final_rotation_layer=self.skip_final_rotation_layer,
        )
        return ansatz, tuple(ansatz.parameters)

    def build_optimizer(self) -> Optimizer:
        return build_optimizer(self.params)

    def build_ansatz_metadata(self, *, num_parameters: int) -> dict[str, Any]:
        return {
            "type": "TwoLocal",
            "rotation_blocks": list(self.rotation_blocks),
            "entanglement_blocks": self.entanglement_blocks,
            "entanglement": self.entanglement,
            "reps": int(self.ansatz_reps),
            "num_parameters": int(num_parameters),
        }


def load_correlation_scan_experiment(
    root: Path,
    *,
    system_name: str,
    experiment_name: str,
    run_label: str,
    title_prefix: str,
    file_stem: str,
    atom_str: str | None = None,
    basis: str | None = None,
    active_electrons: int | None = None,
    active_spatial_orbitals: int | None = None,
    optimizer_maxiter: int = 3_000,
) -> CorrelationScanExperiment:
    """Return the shared HE perturbation-scan configuration for one notebook."""
    params = replace(load_common_params(), optimizer_maxiter=optimizer_maxiter)
    if any(
        value is not None
        for value in (atom_str, basis, active_electrons, active_spatial_orbitals)
    ):
        params = replace(
            params,
            atom_str=params.atom_str if atom_str is None else atom_str,
            basis=params.basis if basis is None else basis,
            active_electrons=(
                params.active_electrons
                if active_electrons is None
                else int(active_electrons)
            ),
            active_spatial_orbitals=(
                params.active_spatial_orbitals
                if active_spatial_orbitals is None
                else int(active_spatial_orbitals)
            ),
        )
    return CorrelationScanExperiment(
        result_path=correlation_analysis_result_path(root, system_name),
        experiment_name=experiment_name,
        run_label=run_label,
        title_prefix=title_prefix,
        file_stem=file_stem,
        params=params,
    )


class RegressionSlopeTermination:
    """Stop SPSA when the regression slope over a recent objective window is flat."""

    def __init__(self, window: int, slope_tol: float) -> None:
        if window < 2:
            raise ValueError("window must be at least 2.")
        if slope_tol <= 0.0:
            raise ValueError("slope_tol must be positive.")
        self.window = int(window)
        self.slope_tol = float(slope_tol)
        self._values: deque[float] = deque(maxlen=self.window)

    def __call__(
        self,
        nfev: int,
        parameters: np.ndarray,
        value: float,
        stepsize: float,
        accepted: bool,
    ) -> bool:
        del nfev, parameters, stepsize, accepted
        self._values.append(float(value))
        if len(self._values) < self.window:
            return False

        y = np.asarray(self._values, dtype=float)
        x = np.arange(self.window, dtype=float)
        slope, _intercept = np.polyfit(x, y, deg=1)
        return abs(float(slope)) < self.slope_tol


def load_common_params() -> ExperimentCommonParams:
    """Return shared defaults used across correlation-analysis notebooks."""
    return ExperimentCommonParams()


def load_rq3_he_config() -> HeExperimentConfig:
    """Return the shared HE configuration used by the noisy HE mirror."""
    return HeExperimentConfig(
        rotation_blocks=("ry", "rz"),
        entanglement_blocks="cx",
        entanglement="full",
        reps=3,
        skip_final_rotation_layer=False,
        initial_span=(-0.8, 0.8),
        num_initializations=50,
        optimizer_name="SPSA",
        optimizer_maxiter=300,
        spsa_termination_window=20,
        spsa_termination_slope_tol=1.0e-5,
    )


def load_rq1_uccsd_config() -> UccsdExperimentConfig:
    """Return the shared UCCSD configuration used by RQ1."""
    return UccsdExperimentConfig(
        initial_span=(-0.8, 0.8),
        num_initializations=50,
        optimizer_name="COBYLA",
        optimizer_maxiter=300,
        spsa_termination_window=20,
        spsa_termination_slope_tol=1.0e-5,
    )


def apply_he_experiment_config(
    params: ExperimentCommonParams,
    config: HeExperimentConfig,
) -> ExperimentCommonParams:
    """Return common params overridden by a shared HE experiment preset."""
    return replace(
        params,
        initial_span=config.initial_span,
        optimizer_name=config.optimizer_name,
        optimizer_maxiter=config.optimizer_maxiter,
        spsa_termination_window=config.spsa_termination_window,
        spsa_termination_slope_tol=config.spsa_termination_slope_tol,
    )


def apply_uccsd_experiment_config(
    params: ExperimentCommonParams,
    config: UccsdExperimentConfig,
) -> ExperimentCommonParams:
    """Return common params overridden by an RQ1 UCCSD preset."""
    return replace(
        params,
        initial_span=config.initial_span,
        optimizer_name=config.optimizer_name,
        optimizer_maxiter=config.optimizer_maxiter,
        spsa_termination_window=config.spsa_termination_window,
        spsa_termination_slope_tol=config.spsa_termination_slope_tol,
    )


def build_he_ansatz(
    num_qubits: int,
    config: HeExperimentConfig,
) -> tuple[QuantumCircuit, list[Parameter]]:
    """Build the shared TwoLocal HE ansatz and return its parameters."""
    ansatz = TwoLocal(
        num_qubits=num_qubits,
        rotation_blocks=list(config.rotation_blocks),
        entanglement_blocks=config.entanglement_blocks,
        entanglement=config.entanglement,
        reps=config.reps,
        skip_final_rotation_layer=config.skip_final_rotation_layer,
    )
    return ansatz, list(ansatz.parameters)


def build_he_ansatz_metadata(
    config: HeExperimentConfig,
    *,
    num_parameters: int,
) -> dict[str, Any]:
    """Build JSON metadata for the shared HE ansatz configuration."""
    return {
        "type": "TwoLocal",
        "rotation_blocks": list(config.rotation_blocks),
        "entanglement_blocks": config.entanglement_blocks,
        "entanglement": config.entanglement,
        "reps": config.reps,
        "skip_final_rotation_layer": config.skip_final_rotation_layer,
        "num_parameters": int(num_parameters),
        "initial_span": [float(config.initial_span[0]), float(config.initial_span[1])],
        "num_initializations": int(config.num_initializations),
        "optimizer": config.optimizer_name,
        "optimizer_maxiter": int(config.optimizer_maxiter),
        "spsa_termination_window": int(config.spsa_termination_window),
        "spsa_termination_slope_tol": float(config.spsa_termination_slope_tol),
        "selection_metric": "minimum_objective_value",
    }


def build_uccsd_ansatz(
    problem: ElectronicStructureProblem,
    mapper: JordanWignerMapper,
) -> tuple[QuantumCircuit, list[Parameter]]:
    """Build the shared UCCSD ansatz and return its ordered parameters."""
    initial_state = HartreeFock(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
    )
    ansatz = UCCSD(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
        initial_state=initial_state,
    )
    return ansatz, list(ansatz.parameters)


def build_uccsd_ansatz_metadata(
    config: UccsdExperimentConfig,
    *,
    num_parameters: int,
) -> dict[str, Any]:
    """Build JSON metadata for the shared UCCSD configuration."""
    return {
        "type": "UCCSD",
        "initial_span": [float(config.initial_span[0]), float(config.initial_span[1])],
        "num_parameters": int(num_parameters),
        "num_initializations": int(config.num_initializations),
        "optimizer": config.optimizer_name,
        "optimizer_maxiter": int(config.optimizer_maxiter),
        "spsa_termination_window": int(config.spsa_termination_window),
        "spsa_termination_slope_tol": float(config.spsa_termination_slope_tol),
        "selection_metric": "minimum_objective_value",
    }


def compute_worker_processes(
    parallel_processes: int,
    task_count: int,
) -> int:
    """Return the number of worker processes used for parallel multi-start runs."""
    return max(1, min(int(parallel_processes), int(task_count)))


def build_measurement_transpile_options(
    basis_gates: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Build deterministic measurement transpilation options."""
    return {
        "basis_gates": list(basis_gates),
        "optimization_level": 0,
        "seed_transpiler": int(seed),
    }


def build_workflow_transpile_options(
    basis_gates: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Build deterministic workflow transpilation options."""
    return {
        "basis_gates": list(basis_gates),
        "seed_transpiler": int(seed),
    }


def resolve_repo_root() -> Path:
    """Return repository root containing src/."""
    root = Path.cwd().resolve()
    while root != root.parent and not (root / "src").exists():
        root = root.parent
    if not (root / "src").exists():
        raise RuntimeError("Could not locate repository root containing src/.")
    return root


def ensure_import_paths(root: Path) -> None:
    """Add src/ and Experiment/ to sys.path."""
    src = root / "src"
    experiment_dir = root / "Experiment"
    for entry in (src, experiment_dir):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)


def build_molecular_context(
    atom: str,
    basis: str,
    active_electrons: int,
    active_spatial_orbitals: int,
) -> MolecularContext:
    """Build mapped molecular active-space operators for one chemistry system."""
    mapper = JordanWignerMapper()
    driver = PySCFDriver(atom=atom, basis=basis)
    full_problem = driver.run()
    transformer = ActiveSpaceTransformer(
        num_electrons=active_electrons,
        num_spatial_orbitals=active_spatial_orbitals,
    )
    transformed = transformer.transform(full_problem)
    if not isinstance(transformed, ElectronicStructureProblem):
        raise TypeError(
            "Active-space transform did not return ElectronicStructureProblem."
        )
    problem = cast(ElectronicStructureProblem, transformed)

    if problem.properties.particle_number is None:
        problem.properties.particle_number = ParticleNumber(
            num_spatial_orbitals=problem.num_spatial_orbitals
        )
    if problem.properties.angular_momentum is None:
        problem.properties.angular_momentum = AngularMomentum(
            num_spatial_orbitals=problem.num_spatial_orbitals
        )

    h_q = cast(SparsePauliOp, mapper.map(problem.hamiltonian.second_q_op()))
    pn_op = problem.properties.particle_number.second_q_ops()["ParticleNumber"]
    s2_op = problem.properties.angular_momentum.second_q_ops()["AngularMomentum"]
    pn_q = cast(SparsePauliOp, mapper.map(pn_op))
    s2_q = cast(SparsePauliOp, mapper.map(s2_op))
    return MolecularContext(
        problem=problem, mapper=mapper, h_q=h_q, pn_q=pn_q, s2_q=s2_q
    )


def build_molecular_context_from_params(
    params: ExperimentCommonParams,
) -> MolecularContext:
    """Build a molecular context directly from shared experiment params."""
    return build_molecular_context(
        atom=params.atom_str,
        basis=params.basis,
        active_electrons=params.active_electrons,
        active_spatial_orbitals=params.active_spatial_orbitals,
    )


def always_run_symmetry_check(_loop_index: int) -> bool:
    """Return True for every optimization step."""
    return True


def never_run_symmetry_check(_loop_index: int) -> bool:
    """Return False for every optimization step."""
    return False


def build_named_test_specs(
    hamiltonian: SparsePauliOp,
    named_operators: Mapping[str, SparsePauliOp],
    *,
    enable_step_symmetry_checks: bool = True,
) -> list["TestSpec"]:
    """Build symmetry specs for a named operator mapping, skipping invalid ones."""
    from sot.oracles import TestSpec

    specs: list[TestSpec] = []
    symmetry_check_policy = (
        always_run_symmetry_check
        if enable_step_symmetry_checks
        else never_run_symmetry_check
    )
    for name, op in named_operators.items():
        try:
            specs.append(
                TestSpec(
                    name=name,
                    op=op,
                    hamiltonian=hamiltonian,
                    symmetry_check_policy=symmetry_check_policy,
                )
            )
        except ValueError:
            continue
    return specs


def build_test_specs(
    hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool = True,
) -> list["TestSpec"]:
    """Build standard N/S^2 symmetry specs, skipping invalid combinations."""
    return build_named_test_specs(
        hamiltonian,
        {"N": pn_q, "S^2": s2_q},
        enable_step_symmetry_checks=enable_step_symmetry_checks,
    )


def build_named_problem_spec(
    hamiltonian: SparsePauliOp,
    named_operators: Mapping[str, SparsePauliOp],
    *,
    enable_step_symmetry_checks: bool = True,
) -> "ProblemSpec":
    from sot.problem import ProblemSpec

    return ProblemSpec(
        hamiltonian=hamiltonian,
        test_specs=build_named_test_specs(
            hamiltonian,
            named_operators,
            enable_step_symmetry_checks=enable_step_symmetry_checks,
        ),
    )


def build_problem_spec(
    hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool = True,
) -> "ProblemSpec":
    return build_named_problem_spec(
        hamiltonian,
        {"N": pn_q, "S^2": s2_q},
        enable_step_symmetry_checks=enable_step_symmetry_checks,
    )


def build_z2lgt_problem_spec(
    hamiltonian: SparsePauliOp,
    star_operators: Mapping[str, SparsePauliOp],
    *,
    enable_step_symmetry_checks: bool = False,
) -> "ProblemSpec":
    """Build a Z2LGT problem spec from named star operators."""
    return build_named_problem_spec(
        hamiltonian,
        star_operators,
        enable_step_symmetry_checks=enable_step_symmetry_checks,
    )


def build_uccsd_ansatz_and_x0(
    problem: ElectronicStructureProblem,
    mapper: JordanWignerMapper,
    seed: int,
    initial_span: tuple[float, float],
):
    """Return (ansatz, parameters, x0) with deterministic initialization."""
    initial_state = HartreeFock(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
    )
    ansatz = UCCSD(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
        initial_state=initial_state,
    )
    parameters = list(ansatz.parameters)
    x0 = build_initial_parameter_values(
        num_parameters=len(parameters),
        seed=seed,
        initial_span=initial_span,
    )
    return ansatz, parameters, x0


def build_initial_parameter_values(
    num_parameters: int,
    seed: int,
    initial_span: tuple[float, float],
) -> np.ndarray:
    """Return deterministic initial parameter values for a variational circuit."""
    rng = np.random.default_rng(seed + 6)
    return rng.uniform(
        low=initial_span[0],
        high=initial_span[1],
        size=num_parameters,
    )


def build_initial_parameter_candidates(
    num_parameters: int,
    seed: int,
    initial_span: tuple[float, float],
    num_candidates: int,
) -> list[dict[str, int | np.ndarray]]:
    """Return deterministic initial-parameter candidates with per-candidate seeds."""
    if num_candidates < 1:
        raise ValueError("num_candidates must be at least 1.")

    candidates: list[dict[str, int | np.ndarray]] = []
    for trial_index in range(num_candidates):
        initialization_seed = seed + trial_index
        candidates.append(
            {
                "trial_index": trial_index,
                "initialization_seed": initialization_seed,
                "initial_parameter_values": build_initial_parameter_values(
                    num_parameters=num_parameters,
                    seed=initialization_seed,
                    initial_span=initial_span,
                ),
            }
        )
    return candidates


def make_fixed_hc_pass_policy(threshold: float) -> Callable[[float, float], bool]:
    """Return threshold-based HC pass policy."""
    return lambda exp_i_h_s, _standard_error: abs(float(exp_i_h_s)) <= float(threshold)


def build_optimizer(params: ExperimentCommonParams) -> Optimizer:
    """Build a shared optimizer from common params."""
    name = params.optimizer_name.upper()
    if name == "COBYLA":
        return COBYLA(
            maxiter=params.optimizer_maxiter,
            rhobeg=params.optimizer_rhobeg,
            tol=params.optimizer_tol,
        )
    if name == "SPSA":
        return SPSA(
            maxiter=params.optimizer_maxiter,
            termination_checker=RegressionSlopeTermination(
                window=params.spsa_termination_window,
                slope_tol=params.spsa_termination_slope_tol,
            ),
        )
    raise ValueError(f"Unsupported optimizer_name: {params.optimizer_name}")


def make_step_commutator_logger(run_name: str) -> Callable[["StepResult"], None]:
    """Create step callback that prints commutator values with standard errors."""
    from sot.oracles import commutator_passes_se_threshold, sigma_ratio

    def _print_step_commutators(step: "StepResult") -> None:
        parts: list[str] = []
        for op_name, value in step.i_h_s_values.items():
            sigma = step.i_h_s_standard_errors[op_name]
            if value is None or sigma is None:
                parts.append(f"{op_name}=skipped")
            else:
                passed = commutator_passes_se_threshold(value, sigma)
                z_value = sigma_ratio(value, sigma)
                parts.append(
                    f"{op_name}:{'PASS' if passed else 'FAIL'} "
                    f"<[H,A]>={value:+.3e} sigma={sigma:.3e} "
                    f"z={z_value:.2f}"
                )
        print(
            f"[{run_name}][step {step.loop_index:03d}] objective={step.objective_value:+.8f}"
            + " | "
            + ", ".join(parts)
        )

    return _print_step_commutators


def build_naive_estimator(
    shots: int,
    parallel_processes: int,
    basis_gates: list[str],
    seed: int,
    sampler_builder: Callable[[int], "BaseSamplerV2"] | None = None,
) -> "NaivePauliEstimator":
    """Build a NaivePauliEstimator for one workflow execution."""
    from sot.estimators.naive import NaivePauliEstimator

    return NaivePauliEstimator(
        shots=shots,
        sampler_factory=sampler_builder,
        seed=seed,
        parallel_processes=parallel_processes,
        measurement_transpile_options={
            "basis_gates": basis_gates,
            "optimization_level": 0,
            "seed_transpiler": seed,
        },
    )


def build_naive_estimator_from_seed(
    seed: int,
    *,
    shots: int,
    parallel_processes: int,
    basis_gates: list[str],
    sampler_builder: Callable[[int], "BaseSamplerV2"] | None = None,
) -> "NaivePauliEstimator":
    """Build a NaivePauliEstimator using a seed-first builder signature."""
    return build_naive_estimator(
        shots=shots,
        parallel_processes=parallel_processes,
        basis_gates=basis_gates,
        seed=int(seed),
        sampler_builder=sampler_builder,
    )


def build_run_trace_payload(
    result: Any,
    hc_operator_name: str = "N",
) -> dict[str, Any]:
    """Build a JSON-serializable summary payload from VQA run result."""
    from sot.oracles import format_oracle_report

    step_results = list(result.step_results)
    indices = [int(step.loop_index) for step in step_results]
    objective_values = [float(step.objective_value) for step in step_results]
    parameter_values = [
        [float(value) for value in np.asarray(step.parameter_values, dtype=float)]
        for step in step_results
    ]
    hc_indices = [
        int(step.loop_index)
        for step in step_results
        if step.i_h_s_values.get(hc_operator_name) is not None
    ]
    hc_values = [
        float(abs(float(step.i_h_s_values[hc_operator_name])))
        for step in step_results
        if step.i_h_s_values.get(hc_operator_name) is not None
    ]
    hc_standard_errors = [
        float(step.i_h_s_standard_errors[hc_operator_name])
        for step in step_results
        if step.i_h_s_values.get(hc_operator_name) is not None
        and step.i_h_s_standard_errors.get(hc_operator_name) is not None
    ]
    return {
        "objective_value": float(result.objective_value),
        "num_steps": len(step_results),
        "indices": indices,
        "objective_values": objective_values,
        "parameter_values": parameter_values,
        "hc_indices": hc_indices,
        "hc_values": hc_values,
        "hc_standard_errors": hc_standard_errors,
        "final_oracle_report_text": format_oracle_report(result.final_oracle_report),
    }


def serialize_step_results(step_results: Sequence["StepResult"]) -> list[dict[str, Any]]:
    """Serialize workflow step records into JSON-compatible dictionaries."""
    return [
        {
            "loop_index": int(step.loop_index),
            "objective_value": float(step.objective_value),
            "parameter_values": [
                float(value)
                for value in np.asarray(step.parameter_values, dtype=float)
            ],
            "i_h_s_values": {
                str(name): None if value is None else float(value)
                for name, value in step.i_h_s_values.items()
            },
            "i_h_s_standard_errors": {
                str(name): None if value is None else float(value)
                for name, value in step.i_h_s_standard_errors.items()
            },
        }
        for step in step_results
    ]


def deserialize_step_results(
    payload: Sequence[Mapping[str, Any]],
) -> list["StepResult"]:
    """Reconstruct workflow step records from serialized JSON payloads."""
    from sot.workflow import StepResult

    return [
        StepResult(
            loop_index=int(item["loop_index"]),
            objective_value=float(item["objective_value"]),
            parameter_values=np.asarray(item["parameter_values"], dtype=float),
            i_h_s_values={
                str(name): None if value is None else float(value)
                for name, value in cast(Mapping[str, Any], item["i_h_s_values"]).items()
            },
            i_h_s_standard_errors={
                str(name): None if value is None else float(value)
                for name, value in cast(
                    Mapping[str, Any], item["i_h_s_standard_errors"]
                ).items()
            },
        )
        for item in payload
    ]


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def correlation_analysis_result_path(
    root: Path,
    system_name: str,
    filename: str = "he_perturbation_scan.json",
) -> Path:
    """Return the canonical result path for a correlation-analysis notebook."""
    return root / "Experiment" / "correlation_analysis" / system_name / filename


def build_correlation_he_ansatz_metadata(
    *,
    reps: int,
    num_parameters: int,
) -> dict[str, Any]:
    """Return shared HE ansatz metadata for correlation-analysis scans."""
    return {
        "type": "TwoLocal",
        "rotation_blocks": ["ry", "rz"],
        "entanglement_blocks": "cx",
        "entanglement": "full",
        "reps": int(reps),
        "num_parameters": int(num_parameters),
    }


def build_correlation_scan_base_payload(
    *,
    experiment_name: str,
    params: ExperimentCommonParams,
    num_starts: int,
    num_perturbations: int,
    num_refine_restarts: int,
    refine_radius_min: float,
    refine_radius_max: float,
    perturb_radius_min: float,
    perturb_radius_max: float,
    exact_energy: float,
    ansatz_metadata: Mapping[str, Any],
    hamiltonian: SparsePauliOp,
    test_operators: Mapping[str, SparsePauliOp],
    parameterized_circuit: QuantumCircuit,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the shared JSON header for a perturbation-scan result payload."""
    payload: dict[str, Any] = {
        "experiment": experiment_name,
        "seed": params.seed,
        "shots": params.shots,
        "parallel_processes": params.parallel_processes,
        "num_starts": num_starts,
        "num_perturbations": num_perturbations,
        "num_refine_restarts": num_refine_restarts,
        "refine_radius_min": float(refine_radius_min),
        "refine_radius_max": float(refine_radius_max),
        "perturb_distribution": "uniform_shell_sphere_uniform_direction",
        "perturb_radius_min": float(perturb_radius_min),
        "perturb_radius_max": float(perturb_radius_max),
        "optimizer_maxiter": params.optimizer_maxiter,
        "optimizer_rhobeg": params.optimizer_rhobeg,
        "optimizer_tol": params.optimizer_tol,
        "estimator": "SimulatePauliEstimator",
        "basis_gates": list(params.basis_gates),
        "ansatz": dict(ansatz_metadata),
        "exact_energy": float(exact_energy),
        "hamiltonian_terms": serialize_sparse_pauli_op(hamiltonian),
        "test_operators": serialize_named_sparse_pauli_ops(test_operators),
        "parameterized_circuit_qpy_base64": serialize_circuit_qpy_base64(
            parameterized_circuit
        ),
    }
    if extra_fields is not None:
        payload.update(dict(extra_fields))
    return payload


def summarize_chemistry_vqa_result(
    result: Any,
    *,
    run_id: int,
) -> dict[str, float | int | list[float]]:
    """Return the shared chemistry summary extracted from a VQA result."""
    oracle_n = result.final_oracle_report["N"]
    oracle_s2 = result.final_oracle_report["S^2"]
    if oracle_n.variance is None or oracle_s2.variance is None:
        raise RuntimeError("N/S^2 variance check is missing in final oracle report.")

    variance_n = float(oracle_n.variance.variance)
    variance_s2 = float(oracle_s2.variance.variance)
    return {
        "run_id": int(run_id),
        "objective_value": float(result.objective_value),
        "variance_n": variance_n,
        "ac_n_abs": abs(variance_n),
        "variance_s2": variance_s2,
        "ac_s2_abs": abs(variance_s2),
        "optimized_params": [
            float(value) for value in np.asarray(result.optimized_params, dtype=float)
        ],
    }


def summarize_named_variance_vqa_result(
    result: Any,
    *,
    run_id: int,
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    named_operators: Mapping[str, SparsePauliOp],
    aggregate_name: str,
    shots: int,
    seed: int,
) -> dict[str, Any]:
    """Return a VQA summary keyed by named absolute variances."""
    from sot.estimators.simulate import SimulatePauliEstimator

    estimator = SimulatePauliEstimator(shots=shots, seed=seed)
    circuit = ansatz.assign_parameters(
        dict(zip(parameters, np.asarray(result.optimized_params, dtype=float)))
    )
    variance_stats = estimator.variance_stats(circuit, list(named_operators.values()))
    variance_map = {
        name: float(abs(float(np.real_if_close(item.variance))))
        for name, item in zip(named_operators.keys(), variance_stats)
    }
    aggregate_variance = float(variance_map[aggregate_name])
    return {
        "run_id": int(run_id),
        "objective_value": float(result.objective_value),
        "variance": aggregate_variance,
        "ac_abs": abs(aggregate_variance),
        "star_variances": variance_map,
        "optimized_params": [
            float(value) for value in np.asarray(result.optimized_params, dtype=float)
        ],
    }


def evaluate_named_operator_absolute_variances(
    *,
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    parameter_values: np.ndarray,
    named_operators: Mapping[str, SparsePauliOp],
    shots: int,
    seed: int,
) -> dict[str, float]:
    """Evaluate absolute variances for a named operator set at one parameter point."""
    from sot.estimators.simulate import SimulatePauliEstimator

    estimator = SimulatePauliEstimator(shots=shots, seed=seed)
    circuit = ansatz.assign_parameters(
        dict(zip(parameters, np.asarray(parameter_values, dtype=float)))
    )
    variance_stats = estimator.variance_stats(circuit, list(named_operators.values()))
    return {
        name: float(abs(float(np.real_if_close(item.variance))))
        for name, item in zip(named_operators.keys(), variance_stats)
    }


def summarize_max_named_variance_vqa_result(
    result: Any,
    *,
    run_id: int,
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    named_operators: Mapping[str, SparsePauliOp],
    shots: int,
    seed: int,
) -> dict[str, Any]:
    """Summarize a VQA result by the maximum named absolute variance."""
    variance_map = evaluate_named_operator_absolute_variances(
        ansatz=ansatz,
        parameters=parameters,
        parameter_values=np.asarray(result.optimized_params, dtype=float),
        named_operators=named_operators,
        shots=shots,
        seed=seed,
    )
    aggregate_variance = float(max(variance_map.values()))
    return {
        "run_id": int(run_id),
        "objective_value": float(result.objective_value),
        "variance": aggregate_variance,
        "ac_abs": abs(aggregate_variance),
        "star_variances": variance_map,
        "optimized_params": [
            float(value) for value in np.asarray(result.optimized_params, dtype=float)
        ],
    }


def _build_named_variance_summary(
    *,
    run_id: int,
    objective_value: float,
    optimized_params: np.ndarray,
    named_abs_variances: Mapping[str, float],
    aggregate_label: str,
    aggregate_abs_variance: float,
) -> dict[str, Any]:
    return {
        "run_id": int(run_id),
        "objective_value": float(objective_value),
        "named_abs_variances": {
            str(name): float(value) for name, value in named_abs_variances.items()
        },
        "aggregate_label": str(aggregate_label),
        "aggregate_abs_variance": float(aggregate_abs_variance),
        "optimized_params": [
            float(value) for value in np.asarray(optimized_params, dtype=float)
        ],
    }


def summarize_generic_named_operator_vqa_result(
    result: Any,
    *,
    run_id: int,
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    named_operators: Mapping[str, SparsePauliOp],
    shots: int,
    seed: int,
    aggregate_label: str,
    aggregate_reducer: Callable[[Mapping[str, float]], float],
) -> dict[str, Any]:
    """Summarize a VQA result with a shared named-operator payload shape."""
    named_abs_variances = evaluate_named_operator_absolute_variances(
        ansatz=ansatz,
        parameters=parameters,
        parameter_values=np.asarray(result.optimized_params, dtype=float),
        named_operators=named_operators,
        shots=shots,
        seed=seed,
    )
    return _build_named_variance_summary(
        run_id=run_id,
        objective_value=float(result.objective_value),
        optimized_params=np.asarray(result.optimized_params, dtype=float),
        named_abs_variances=named_abs_variances,
        aggregate_label=aggregate_label,
        aggregate_abs_variance=float(aggregate_reducer(named_abs_variances)),
    )


def optimize_random_start(
    run_id: int,
    *,
    initial_span: tuple[float, float],
    num_parameters: int,
    random_seed: int,
    problem_spec: "ProblemSpec",
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    optimizer: Optimizer,
    shots: int,
    estimator_seed_offset: int,
    basis_gates: Sequence[str],
    transpiler_seed: int,
    named_operators: Mapping[str, SparsePauliOp],
    summary_seed_offset: int,
    aggregate_label: str,
    aggregate_reducer: Callable[[Mapping[str, float]], float],
) -> dict[str, Any]:
    """Run one randomized multi-start optimization."""
    rng = np.random.default_rng(random_seed + int(run_id))
    initial_values = rng.uniform(
        low=float(initial_span[0]),
        high=float(initial_span[1]),
        size=num_parameters,
    )
    return optimize_vqa_from_initial_parameters(
        problem_spec=problem_spec,
        ansatz=ansatz,
        parameters=parameters,
        optimizer=optimizer,
        shots=shots,
        seed=estimator_seed_offset + int(run_id),
        basis_gates=basis_gates,
        transpiler_seed=transpiler_seed,
        initial_values=np.asarray(initial_values, dtype=float),
        summary_builder=lambda result: summarize_generic_named_operator_vqa_result(
            result,
            run_id=int(run_id),
            ansatz=ansatz,
            parameters=parameters,
            named_operators=named_operators,
            shots=shots,
            seed=summary_seed_offset + int(run_id),
            aggregate_label=aggregate_label,
            aggregate_reducer=aggregate_reducer,
        ),
    )


def optimize_refinement_task(
    task: tuple[int, list[float]],
    *,
    problem_spec: "ProblemSpec",
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    optimizer: Optimizer,
    shots: int,
    estimator_seed_offset: int,
    basis_gates: Sequence[str],
    transpiler_seed: int,
    named_operators: Mapping[str, SparsePauliOp],
    summary_seed_offset: int,
    aggregate_label: str,
    aggregate_reducer: Callable[[Mapping[str, float]], float],
) -> dict[str, Any]:
    """Run one refinement optimization from a provided initial point."""
    run_id, theta_list = task
    return optimize_vqa_from_initial_parameters(
        problem_spec=problem_spec,
        ansatz=ansatz,
        parameters=parameters,
        optimizer=optimizer,
        shots=shots,
        seed=estimator_seed_offset + int(run_id),
        basis_gates=basis_gates,
        transpiler_seed=transpiler_seed,
        initial_values=np.asarray(theta_list, dtype=float),
        summary_builder=lambda result: summarize_generic_named_operator_vqa_result(
            result,
            run_id=int(run_id),
            ansatz=ansatz,
            parameters=parameters,
            named_operators=named_operators,
            shots=shots,
            seed=summary_seed_offset + int(run_id),
            aggregate_label=aggregate_label,
            aggregate_reducer=aggregate_reducer,
        ),
    )


def evaluate_named_operator_perturbation_task(
    task: tuple[int, list[float]],
    *,
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    hamiltonian: SparsePauliOp,
    exact_energy: float,
    named_operators: Mapping[str, SparsePauliOp],
    shots: int,
    energy_seed_offset: int,
    variance_seed_offset: int,
    aggregate_label: str,
    aggregate_reducer: Callable[[Mapping[str, float]], float],
) -> dict[str, Any]:
    """Evaluate one perturbation point using the shared named-operator format."""
    from sot.estimators.simulate import SimulatePauliEstimator

    perturb_id, theta_list = task
    theta = np.asarray(theta_list, dtype=float)

    energy_estimator = SimulatePauliEstimator(
        shots=shots,
        seed=energy_seed_offset + int(perturb_id),
    )
    circuit = ansatz.assign_parameters(dict(zip(parameters, theta)))
    energy_stats = energy_estimator.expectation_sparse_pauli_list_stats(
        circuit,
        [hamiltonian],
    )[0]
    named_abs_variances = evaluate_named_operator_absolute_variances(
        ansatz=ansatz,
        parameters=parameters,
        parameter_values=theta,
        named_operators=named_operators,
        shots=shots,
        seed=variance_seed_offset + int(perturb_id),
    )
    energy = float(np.real_if_close(energy_stats.exp))
    delta_e = energy - float(exact_energy)
    return {
        "perturb_id": int(perturb_id),
        "energy": energy,
        "delta_e": float(delta_e),
        "abs_delta_e": abs(float(delta_e)),
        "named_abs_variances": {
            str(name): float(value) for name, value in named_abs_variances.items()
        },
        "aggregate_label": str(aggregate_label),
        "aggregate_abs_variance": float(aggregate_reducer(named_abs_variances)),
    }


def build_named_operator_scan_runtime(
    *,
    experiment: CorrelationScanExperiment,
    num_qubits: int,
    exact_energy: float,
    hamiltonian: SparsePauliOp,
    named_operators: Mapping[str, SparsePauliOp],
    problem_spec: "ProblemSpec",
    aggregate_label: str,
    aggregate_reducer: Callable[[Mapping[str, float]], float],
    extra_fields: Mapping[str, Any] | None = None,
) -> NamedOperatorScanRuntime:
    """Build the shared runtime bundle used by perturbation-scan notebooks."""
    parameterized_circuit, parameters = experiment.build_ansatz(num_qubits)
    optimizer = experiment.build_optimizer()
    base_payload = build_correlation_scan_base_payload(
        experiment_name=experiment.experiment_name,
        params=experiment.params,
        num_starts=experiment.num_starts,
        num_perturbations=experiment.num_perturbations,
        num_refine_restarts=experiment.num_refine_restarts,
        refine_radius_min=experiment.refine_radius_min,
        refine_radius_max=experiment.refine_radius_max,
        perturb_radius_min=experiment.perturb_radius_min,
        perturb_radius_max=experiment.perturb_radius_max,
        exact_energy=exact_energy,
        ansatz_metadata=experiment.build_ansatz_metadata(num_parameters=len(parameters)),
        hamiltonian=hamiltonian,
        test_operators=named_operators,
        parameterized_circuit=parameterized_circuit,
        extra_fields=extra_fields,
    )
    return NamedOperatorScanRuntime(
        parameterized_circuit=parameterized_circuit,
        parameters=tuple(parameters),
        base_payload=base_payload,
        partial_result_saver=partial(
            save_correlation_scan_partial_result,
            experiment.result_path,
            base_payload=base_payload,
        ),
        optimize_one_start=partial(
            optimize_random_start,
            initial_span=experiment.initial_span,
            num_parameters=len(parameters),
            random_seed=experiment.params.seed + 10_000,
            problem_spec=problem_spec,
            ansatz=parameterized_circuit,
            parameters=parameters,
            optimizer=optimizer,
            shots=experiment.params.shots,
            estimator_seed_offset=experiment.params.seed + 2_000,
            basis_gates=experiment.params.basis_gates,
            transpiler_seed=experiment.params.seed,
            named_operators=named_operators,
            summary_seed_offset=experiment.params.seed + 90_000,
            aggregate_label=aggregate_label,
            aggregate_reducer=aggregate_reducer,
        ),
        optimize_one_refinement=partial(
            optimize_refinement_task,
            problem_spec=problem_spec,
            ansatz=parameterized_circuit,
            parameters=parameters,
            optimizer=optimizer,
            shots=experiment.params.shots,
            estimator_seed_offset=experiment.params.seed + 2_000,
            basis_gates=experiment.params.basis_gates,
            transpiler_seed=experiment.params.seed,
            named_operators=named_operators,
            summary_seed_offset=experiment.params.seed + 90_000,
            aggregate_label=aggregate_label,
            aggregate_reducer=aggregate_reducer,
        ),
        evaluate_perturbed=partial(
            evaluate_named_operator_perturbation_task,
            ansatz=parameterized_circuit,
            parameters=parameters,
            hamiltonian=hamiltonian,
            exact_energy=exact_energy,
            named_operators=named_operators,
            shots=experiment.params.shots,
            energy_seed_offset=experiment.params.seed + 70_000,
            variance_seed_offset=experiment.params.seed + 80_000,
            aggregate_label=aggregate_label,
            aggregate_reducer=aggregate_reducer,
        ),
    )


def build_chemistry_scan_runtime(
    *,
    experiment: CorrelationScanExperiment,
    exact_energy: float,
    hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    problem_spec: "ProblemSpec",
) -> NamedOperatorScanRuntime:
    """Build the shared chemistry scan runtime used by H2/LiH/BeH2/H2O."""
    return build_named_operator_scan_runtime(
        experiment=experiment,
        num_qubits=hamiltonian.num_qubits,
        exact_energy=exact_energy,
        hamiltonian=hamiltonian,
        named_operators={"N": pn_q, "S^2": s2_q},
        problem_spec=problem_spec,
        aggregate_label="max(|Var(N)|, |Var(S^2)|)",
        aggregate_reducer=max_named_abs_variance,
    )


def build_z2lgt_scan_runtime(
    *,
    experiment: CorrelationScanExperiment,
    exact_energy: float,
    hamiltonian: SparsePauliOp,
    named_operators: Mapping[str, SparsePauliOp],
    problem_spec: "ProblemSpec",
    aggregate_label: str,
    aggregate_key: str,
    star_names: Sequence[str],
) -> NamedOperatorScanRuntime:
    """Build the shared Z2LGT scan runtime."""
    return build_named_operator_scan_runtime(
        experiment=experiment,
        num_qubits=hamiltonian.num_qubits,
        exact_energy=exact_energy,
        hamiltonian=hamiltonian,
        named_operators=dict(named_operators),
        problem_spec=problem_spec,
        aggregate_label=aggregate_label,
        aggregate_reducer=max_named_abs_variance,
        extra_fields={
            "aggregate_label": aggregate_label,
            "aggregate_key": aggregate_key,
            "star_names": list(star_names),
        },
    )


def build_best_run_payload(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a best-run record into a plain JSON-serializable payload."""
    payload: dict[str, Any] = {}
    for key, value in entry.items():
        if key == "optimized_params":
            payload[key] = [float(item) for item in np.asarray(value, dtype=float)]
        elif isinstance(value, Mapping):
            payload[key] = {
                str(map_key): float(map_value)
                for map_key, map_value in value.items()
            }
        elif isinstance(value, (np.floating, float)):
            payload[key] = float(value)
        elif isinstance(value, (np.integer, int)):
            payload[key] = int(value)
        else:
            payload[key] = value
    return payload


def save_correlation_scan_partial_result(
    result_path: Path,
    *,
    base_payload: Mapping[str, Any],
    best_start: Mapping[str, Any],
    starts: Sequence[Mapping[str, Any]],
    best: Mapping[str, Any] | None = None,
    refinement_runs: Sequence[Mapping[str, Any]] | None = None,
    perturbations: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Persist an intermediate perturbation-scan payload for resume/rerender flows."""
    payload = dict(base_payload)
    payload["best_start"] = dict(best_start)
    payload["best"] = dict(best if best is not None else best_start)
    payload["starts"] = [dict(item) for item in starts]
    payload["refinement_runs"] = [dict(item) for item in refinement_runs or []]
    payload["perturbations"] = [dict(item) for item in perturbations or []]
    save_json(result_path, payload)


def _safe_corrcoef(x_values: np.ndarray, y_values: np.ndarray) -> float:
    if len(x_values) < 2 or len(y_values) < 2:
        return float("nan")
    return float(np.corrcoef(x_values, y_values)[0, 1])


def max_named_abs_variance(values: Mapping[str, float]) -> float:
    """Return the maximum absolute variance across named operators."""
    return float(max(values.values()))


def format_max_abs_variance_label(names: Sequence[str]) -> str:
    """Return a display label for the maximum absolute variance over names."""
    return "max(" + ", ".join(f"|Var({name})|" for name in names) + ")"


def build_chemistry_perturbation_scan_payload(
    *,
    base_payload: Mapping[str, Any],
    best_start: Mapping[str, Any],
    best: Mapping[str, Any],
    refinement_runs: Sequence[Mapping[str, Any]],
    start_results: Sequence[Mapping[str, Any]],
    perturb_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return the shared chemistry perturbation-scan payload."""
    abs_delta_e = np.asarray(
        [float(item["abs_delta_e"]) for item in perturb_results],
        dtype=float,
    )
    ac_n_abs = np.asarray(
        [
            float(
                item.get("ac_n_abs", cast(Mapping[str, Any], item["named_abs_variances"])["N"])
            )
            for item in perturb_results
        ],
        dtype=float,
    )
    ac_s2_abs = np.asarray(
        [
            float(
                item.get(
                    "ac_s2_abs",
                    cast(Mapping[str, Any], item["named_abs_variances"])["S^2"],
                )
            )
            for item in perturb_results
        ],
        dtype=float,
    )

    payload = dict(base_payload)
    payload["best_start"] = dict(best_start)
    payload["best"] = dict(best)
    payload["refinement_runs"] = list(refinement_runs)
    payload["starts"] = list(start_results)
    payload["perturbations"] = list(perturb_results)
    payload["pearson_corr_abs_delta_e_vs_ac_n"] = _safe_corrcoef(abs_delta_e, ac_n_abs)
    payload["pearson_corr_abs_delta_e_vs_ac_s2"] = _safe_corrcoef(abs_delta_e, ac_s2_abs)
    return payload


def build_z2lgt_perturbation_scan_payload(
    *,
    base_payload: Mapping[str, Any],
    best_start: Mapping[str, Any],
    best: Mapping[str, Any],
    refinement_runs: Sequence[Mapping[str, Any]],
    start_results: Sequence[Mapping[str, Any]],
    perturb_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return the shared Z2LGT perturbation-scan payload."""
    abs_delta_e = np.asarray(
        [float(item["abs_delta_e"]) for item in perturb_results],
        dtype=float,
    )
    ac_abs = np.asarray(
        [
            float(item.get("ac_abs", item.get("aggregate_abs_variance")))
            for item in perturb_results
        ],
        dtype=float,
    )

    payload = dict(base_payload)
    payload["best_start"] = dict(best_start)
    payload["best"] = dict(best)
    payload["starts"] = list(start_results)
    payload["refinement_runs"] = list(refinement_runs)
    payload["perturbations"] = list(perturb_results)
    payload["pearson_corr_abs_delta_e_vs_ac_abs"] = _safe_corrcoef(abs_delta_e, ac_abs)
    return payload


def sample_random_shell_perturbations(
    reference_params: np.ndarray,
    *,
    seed: int,
    num_perturbations: int,
    radius_min: float,
    radius_max: float,
) -> np.ndarray:
    """Sample perturbation points in a random spherical shell around a reference."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(num_perturbations, len(reference_params)),
    )
    direction_norms = np.linalg.norm(directions, axis=1, keepdims=True)
    direction_norms = np.where(direction_norms == 0.0, 1.0, direction_norms)
    unit_directions = directions / direction_norms
    radii = rng.uniform(
        low=radius_min,
        high=radius_max,
        size=(num_perturbations, 1),
    )
    return reference_params[None, :] + radii * unit_directions


def build_shell_tasks(
    reference_params: np.ndarray,
    *,
    seed: int,
    count: int,
    radius_min: float,
    radius_max: float,
    run_id_offset: int = 0,
) -> list[tuple[int, list[float]]]:
    """Return indexed shell-sampled parameter vectors for parallel evaluation."""
    points = sample_random_shell_perturbations(
        reference_params,
        seed=seed,
        num_perturbations=count,
        radius_min=radius_min,
        radius_max=radius_max,
    )
    return [
        (run_id_offset + index, points[index].tolist())
        for index in range(count)
    ]


def optimize_vqa_from_initial_parameters(
    *,
    problem_spec: "ProblemSpec",
    ansatz: QuantumCircuit,
    parameters: Sequence[Parameter],
    optimizer: Optimizer,
    shots: int,
    seed: int,
    basis_gates: Sequence[str],
    transpiler_seed: int,
    initial_values: np.ndarray,
    summary_builder: Callable[[Any], Mapping[str, Any]],
) -> dict[str, Any]:
    """Run one VQA optimization from a fixed initial point and summarize it."""
    from sot.estimators.simulate import SimulatePauliEstimator
    from sot.workflow import VqaWorkflow

    estimator = SimulatePauliEstimator(shots=shots, seed=seed)
    workflow = VqaWorkflow(
        problem_spec=problem_spec,
        circuit=ansatz,
        parameters=list(parameters),
        optimizer=optimizer,
        estimator=estimator,
        initial_parameter_values=np.asarray(initial_values, dtype=float),
        transpile_options={
            "basis_gates": list(basis_gates),
            "seed_transpiler": int(transpiler_seed),
        },
    )
    result = workflow.run(callback=None)
    return dict(summary_builder(result))


def _collect_ordered_results(
    pool: Any,
    tasks: Sequence[Any],
    worker: Callable[[Any], Mapping[str, Any]],
    *,
    expected_ids: Sequence[int],
    item_id_key: str,
    progress_formatter: Callable[[Mapping[str, Any], int], str],
) -> list[dict[str, Any]]:
    received: dict[int, dict[str, Any]] = {}
    ordered_results: list[dict[str, Any]] = []
    expected_iter = iter(expected_ids)
    next_expected_id = next(expected_iter, None)

    for item in pool.imap_unordered(worker, tasks, chunksize=1):
        item_dict = dict(item)
        received[int(item_dict[item_id_key])] = item_dict
        while next_expected_id is not None and next_expected_id in received:
            ordered = received.pop(next_expected_id)
            ordered_results.append(ordered)
            print(progress_formatter(ordered, len(ordered_results)))
            next_expected_id = next(expected_iter, None)

    return ordered_results


def run_multistart_and_refinement(
    *,
    ctx_mp: Any,
    parallel_processes: int,
    num_starts: int,
    num_refine_restarts: int,
    refine_seed: int,
    refine_radius_min: float,
    refine_radius_max: float,
    run_label: str,
    optimize_one_start: Callable[[int], Mapping[str, Any]],
    optimize_one_refinement: Callable[[tuple[int, list[float]]], Mapping[str, Any]],
    best_payload_builder: Callable[[Mapping[str, Any]], dict[str, Any]],
    partial_result_saver: Callable[..., None],
    start_progress_formatter: Callable[[Mapping[str, Any], int], str],
    refine_progress_formatter: Callable[[Mapping[str, Any], int], str],
    refine_run_id_offset: int = 100_000,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the shared multi-start flow and optional refinement phase."""
    start_workers = max(1, min(parallel_processes, num_starts))
    print(
        f"[{run_label}] starts multiprocessing: workers={start_workers}, "
        "nested_workers_per_process=1"
    )
    start_results: list[dict[str, Any]] = []
    best_start_so_far: dict[str, Any] | None = None
    with ctx_mp.Pool(processes=start_workers) as pool:
        for ordered in _collect_ordered_results(
            pool,
            list(range(num_starts)),
            optimize_one_start,
            expected_ids=list(range(num_starts)),
            item_id_key="run_id",
            progress_formatter=start_progress_formatter,
        ):
            start_results.append(ordered)
            if best_start_so_far is None or float(ordered["objective_value"]) < float(
                best_start_so_far["objective_value"]
            ):
                best_start_so_far = ordered
                partial_best_start = best_payload_builder(best_start_so_far)
                partial_result_saver(
                    best_start=partial_best_start,
                    best=partial_best_start,
                    starts=start_results,
                    refinement_runs=[],
                )
                print(
                    f"[{run_label}] best start updated run_id={int(best_start_so_far['run_id'])} "
                    f"objective={float(best_start_so_far['objective_value']):+.8f}"
                )

    if best_start_so_far is None:
        raise RuntimeError("Multi-start search produced no results.")

    best_start = best_payload_builder(best_start_so_far)
    print(
        f"[{run_label}] best start run_id={int(best_start['run_id'])} "
        f"objective={float(best_start['objective_value']):+.8f}"
    )

    if num_refine_restarts <= 0:
        print(f"[{run_label}] refinement skipped: num_refine_restarts={num_refine_restarts}")
        best = dict(best_start)
        partial_result_saver(
            best_start=best_start,
            best=best,
            starts=start_results,
            refinement_runs=[],
        )
        return best_start, best, start_results, []

    refine_tasks = build_shell_tasks(
        np.asarray(best_start["optimized_params"], dtype=float),
        seed=refine_seed,
        count=num_refine_restarts,
        radius_min=refine_radius_min,
        radius_max=refine_radius_max,
        run_id_offset=refine_run_id_offset,
    )
    refine_workers = max(1, min(parallel_processes, num_refine_restarts))
    print(
        f"[{run_label}] refinement multiprocessing: workers={refine_workers}, "
        "nested_workers_per_process=1"
    )

    refinement_runs: list[dict[str, Any]] = []
    best_so_far = dict(best_start)
    with ctx_mp.Pool(processes=refine_workers) as pool:
        for ordered in _collect_ordered_results(
            pool,
            refine_tasks,
            optimize_one_refinement,
            expected_ids=[
                refine_run_id_offset + index for index in range(num_refine_restarts)
            ],
            item_id_key="run_id",
            progress_formatter=refine_progress_formatter,
        ):
            refinement_runs.append(ordered)
            if float(ordered["objective_value"]) < float(best_so_far["objective_value"]):
                best_so_far = dict(ordered)
                partial_best = best_payload_builder(best_so_far)
                partial_result_saver(
                    best_start=best_start,
                    best=partial_best,
                    starts=start_results,
                    refinement_runs=refinement_runs,
                )
                print(
                    f"[{run_label}] refined best updated run_id={int(best_so_far['run_id'])} "
                    f"objective={float(best_so_far['objective_value']):+.8f}"
                )

    best = best_payload_builder(best_so_far)
    partial_result_saver(
        best_start=best_start,
        best=best,
        starts=start_results,
        refinement_runs=refinement_runs,
    )
    return best_start, best, start_results, refinement_runs


def run_saved_perturbation_scan(
    *,
    ctx_mp: Any,
    result_path: Path,
    run_label: str,
    worker_processes: int,
    num_perturbations: int,
    perturb_seed: int,
    perturb_radius_min: float,
    perturb_radius_max: float,
    evaluate_perturbed: Callable[[tuple[int, list[float]]], Mapping[str, Any]],
    progress_formatter: Callable[[Mapping[str, Any]], str],
    payload_builder: Callable[..., dict[str, Any]],
    base_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Load the saved best point, run the perturbation scan, and resave JSON."""
    prior_payload = load_json(result_path)
    best_start = cast(Mapping[str, Any], prior_payload["best_start"])
    best = cast(Mapping[str, Any], prior_payload.get("best") or best_start)
    refinement_runs = list(cast(Sequence[Mapping[str, Any]], prior_payload.get("refinement_runs", [])))
    start_results = list(cast(Sequence[Mapping[str, Any]], prior_payload.get("starts", [])))
    print(
        f"[{run_label}] loaded best run_id={int(best['run_id'])} "
        f"objective={float(best['objective_value']):+.8f}"
    )

    perturb_tasks = build_shell_tasks(
        np.asarray(best["optimized_params"], dtype=float),
        seed=perturb_seed,
        count=num_perturbations,
        radius_min=perturb_radius_min,
        radius_max=perturb_radius_max,
    )
    print(
        f"[{run_label}] perturb multiprocessing: workers={worker_processes}, "
        "nested_workers_per_process=1"
    )
    with ctx_mp.Pool(processes=worker_processes) as pool:
        perturb_results = collect_ordered_parallel_results(
            pool,
            perturb_tasks,
            evaluate_perturbed,
            run_label=run_label,
            progress_formatter=progress_formatter,
        )

    payload = payload_builder(
        base_payload=base_payload,
        best_start=best_start,
        best=best,
        refinement_runs=refinement_runs,
        start_results=start_results,
        perturb_results=perturb_results,
    )
    save_json(result_path, payload)
    return payload


def collect_ordered_parallel_results(
    pool: Any,
    tasks: Sequence[Any],
    worker: Callable[[Any], Mapping[str, Any]],
    *,
    run_label: str,
    progress_formatter: Callable[[Mapping[str, Any]], str],
) -> list[dict[str, Any]]:
    """Collect `perturb_id`-keyed multiprocessing results in deterministic order."""
    received: dict[int, dict[str, Any]] = {}
    ordered_results: list[dict[str, Any]] = []
    next_id = 0

    for item in pool.imap_unordered(worker, tasks, chunksize=1):
        received[int(item["perturb_id"])] = dict(item)
        while next_id in received:
            ordered = received.pop(next_id)
            print(
                f"[{run_label}] perturb {next_id + 1:04d}/{len(tasks)} "
                f"{progress_formatter(ordered)}"
            )
            ordered_results.append(ordered)
            next_id += 1

    return ordered_results


def experiment_results_path(root: Path, experiment_name: str, filename: str) -> Path:
    """Return the canonical results path for a named experiment directory."""
    return root / "Experiment" / experiment_name / "results" / filename


def serialize_sparse_pauli_op(op: SparsePauliOp) -> list[dict[str, float | str]]:
    """Return a JSON-serializable, deterministically ordered Pauli-term payload."""
    payload: list[dict[str, float | str]] = []
    for label, coeff in sorted(op.simplify().to_list(), key=lambda item: item[0]):
        value = complex(coeff)
        payload.append(
            {
                "label": label,
                "coeff_real": float(value.real),
                "coeff_imag": float(value.imag),
            }
        )
    return payload


def serialize_named_sparse_pauli_ops(
    operators: Mapping[str, SparsePauliOp],
) -> dict[str, list[dict[str, float | str]]]:
    """Return named Pauli operators serialized with deterministic ordering."""
    return {
        name: serialize_sparse_pauli_op(operator)
        for name, operator in sorted(operators.items())
    }


def deserialize_sparse_pauli_op(
    payload: Sequence[Mapping[str, float | str]],
) -> SparsePauliOp:
    """Rebuild a SparsePauliOp from serialized Pauli-term payload."""
    return SparsePauliOp.from_list(
        [
            (
                str(item["label"]),
                complex(float(item["coeff_real"]), float(item["coeff_imag"])),
            )
            for item in payload
        ]
    )


def deserialize_named_sparse_pauli_ops(
    payload: Mapping[str, Sequence[Mapping[str, float | str]]],
) -> dict[str, SparsePauliOp]:
    """Rebuild named SparsePauliOp objects from serialized payloads."""
    return {
        name: deserialize_sparse_pauli_op(operator_payload)
        for name, operator_payload in payload.items()
    }


def deserialize_circuit_qpy_base64(payload: str) -> Any:
    """Rebuild a circuit from a base64-encoded QPY payload."""
    from qiskit import qpy

    with io.BytesIO(base64.b64decode(payload.encode("ascii"))) as buffer:
        programs = qpy.load(buffer)
    if len(programs) != 1:
        raise ValueError("Serialized QPY payload must contain exactly one circuit.")
    return programs[0]


def serialize_circuit_qpy_base64(circuit: Any) -> str:
    """Return a base64-encoded QPY payload for one circuit."""
    from qiskit import qpy

    with io.BytesIO() as buffer:
        qpy.dump(circuit, buffer)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def format_sparse_pauli_op(op: SparsePauliOp, max_terms: int | None = 12) -> str:
    """Return a multi-line summary for a SparsePauliOp."""
    terms: list[str] = []
    for idx, (label, coeff) in enumerate(
        zip(op.paulis.to_labels(), op.coeffs, strict=False)
    ):
        if max_terms is not None and idx >= max_terms:
            break
        value = complex(coeff)
        if abs(value.imag) < 1e-12:
            coeff_text = f"{value.real:+.8f}"
        else:
            coeff_text = f"{value.real:+.8f}{value.imag:+.8f}j"
        terms.append(f"{idx:02d}: {coeff_text} * {label}")
    return "\n".join(terms)


def format_test_specs_summary(test_specs: list["TestSpec"]) -> str:
    """Return a compact human-readable summary for configured test specs."""
    lines: list[str] = []
    for spec in test_specs:
        lines.append(
            f"- {spec.name}: final_commutator={spec.enable_final_commutator_check}, "
            f"final_variance={spec.enable_variance_check}"
        )
    return "\n".join(lines)
