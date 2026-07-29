from __future__ import annotations

import base64
from collections import deque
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

from sot.estimator import Estimator
from sot.experiment_runner import InitialPointCandidate, MultiStartSelection, WorkflowRunSummary, enrich_best_result
from sot.oracles import TestSpec
from sot.problem import ProblemSpec
from sot.workflow import VqaWorkflowResult


@dataclass(frozen=True)
class MolecularContext:
    problem: ElectronicStructureProblem
    mapper: JordanWignerMapper
    h_q: SparsePauliOp
    pn_q: SparsePauliOp
    s2_q: SparsePauliOp


@dataclass(frozen=True)
class ExperimentCommonParams:
    seed: int = 11065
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
    """Return shared defaults used across noiseless fault-detection notebooks."""
    return ExperimentCommonParams()


def load_rq3_he_config() -> HeExperimentConfig:
    """Return the shared HE configuration mirrored from insert_noise."""
    return HeExperimentConfig(
        rotation_blocks=("ry",),
        entanglement_blocks="cx",
        entanglement="linear",
        reps=2,
        skip_final_rotation_layer=False,
        initial_span=(-0.8, 0.8),
        num_initializations=50,
        optimizer_name="COBYLA",
        optimizer_maxiter=200,
        spsa_termination_window=20,
        spsa_termination_slope_tol=1.0e-5,
    )


def load_noiseless_he_config() -> HeExperimentConfig:
    """Return the HE baseline configuration used by noiseless_HE."""
    return load_rq3_he_config()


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
    """Build mapped H2 active-space operators used across experiment notebooks."""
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


def build_test_specs(
    hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool = True,
) -> list["TestSpec"]:
    """Build standard N/S^2 symmetry specs, skipping invalid combinations."""
    from sot.oracles import TestSpec

    specs: list[TestSpec] = []
    for name, op in (("N", pn_q), ("S^2", s2_q)):
        try:
            specs.append(
                TestSpec(
                    name=name,
                    op=op,
                    hamiltonian=hamiltonian,
                    symmetry_check_policy=(
                        (lambda _loop_index: True)
                        if enable_step_symmetry_checks
                        else (lambda _loop_index: False)
                    ),
                )
            )
        except ValueError:
            continue
    return specs


def build_problem_spec(
    hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool = True,
) -> "ProblemSpec":
    from sot.problem import ProblemSpec

    return ProblemSpec(
        hamiltonian=hamiltonian,
        test_specs=build_test_specs(
            hamiltonian,
            pn_q,
            s2_q,
            enable_step_symmetry_checks=enable_step_symmetry_checks,
        ),
    )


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


RQ1_CONFIG = load_noiseless_he_config()
NOISELESS_HE_CONFIG = RQ1_CONFIG


def fault_detection_noiseless_he_root(root: Path) -> Path:
    """Return the root directory for noiseless_HE fault-detection experiments."""
    return root / "Experiment" / "fault_detection" / "noiseless_HE"


def noiseless_he_baseline_path(root: Path) -> Path:
    """Return the colocated noiseless_HE baseline JSON path."""
    return fault_detection_noiseless_he_root(root) / "baseline" / "experiment.json"


def serialize_relative_path(path: Path, *, start: Path) -> str:
    """Serialize one path relative to a stable starting directory."""
    return Path(os.path.relpath(path, start=start)).as_posix()


@dataclass(frozen=True)
class Rq1BaselineArtifacts:
    baseline_payload: dict[str, Any]
    hamiltonian: SparsePauliOp
    test_operators: dict[str, SparsePauliOp]
    circuit: QuantumCircuit


def load_rq1_params() -> ExperimentCommonParams:
    """Return the shared HE configuration used throughout noiseless_HE."""
    return apply_he_experiment_config(load_common_params(), NOISELESS_HE_CONFIG)


def build_problem_spec_with_reference_tests(
    objective_hamiltonian: SparsePauliOp,
    test_reference_hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool,
) -> ProblemSpec:
    """Build a problem spec that optimizes one Hamiltonian and tests against another."""
    policy = (
        (lambda _loop_index: True)
        if enable_step_symmetry_checks
        else (lambda _loop_index: False)
    )
    specs = [
        TestSpec(
            name="N",
            op=pn_q,
            hamiltonian=test_reference_hamiltonian,
            symmetry_check_policy=policy,
        ),
        TestSpec(
            name="S^2",
            op=s2_q,
            hamiltonian=test_reference_hamiltonian,
            symmetry_check_policy=policy,
        ),
    ]
    return ProblemSpec(hamiltonian=objective_hamiltonian, test_specs=specs)


def build_candidate_records(
    num_parameters: int,
    *,
    seed: int,
    initial_span: tuple[float, float],
    num_candidates: int,
) -> list[InitialPointCandidate]:
    """Return deterministic multi-start candidates for one variational circuit."""
    raw_candidates = build_initial_parameter_candidates(
        num_parameters=num_parameters,
        seed=seed,
        initial_span=initial_span,
        num_candidates=num_candidates,
    )
    return [
        InitialPointCandidate(
            run_id=int(item["trial_index"]),
            initialization_seed=int(item["initialization_seed"]),
            initial_parameter_values=np.asarray(
                item["initial_parameter_values"],
                dtype=float,
            ),
        )
        for item in raw_candidates
    ]


def build_run_payload_from_runs(
    *,
    runs: Sequence[WorkflowRunSummary],
    best_summary: WorkflowRunSummary,
    result: VqaWorkflowResult,
) -> dict[str, Any]:
    """Build the standard JSON payload for one selected run."""
    n_payload = build_run_trace_payload(result, hc_operator_name="N")
    s2_payload = build_run_trace_payload(result, hc_operator_name="S^2")
    return {
        "initialization_seed": int(best_summary.initialization_seed),
        "initial_parameter_values": [
            float(value) for value in best_summary.initial_parameter_values
        ],
        "optimized_params": [float(value) for value in result.optimized_params],
        "objective_value": float(result.objective_value),
        "num_steps": int(n_payload["num_steps"]),
        "indices": list(n_payload["indices"]),
        "objective_values": list(n_payload["objective_values"]),
        "parameter_values": list(n_payload["parameter_values"]),
        "final_oracle_report_text": str(n_payload["final_oracle_report_text"]),
        "hc": {
            "N": {
                "indices": list(n_payload["hc_indices"]),
                "values": list(n_payload["hc_values"]),
                "standard_errors": list(n_payload["hc_standard_errors"]),
            },
            "S^2": {
                "indices": list(s2_payload["hc_indices"]),
                "values": list(s2_payload["hc_values"]),
                "standard_errors": list(s2_payload["hc_standard_errors"]),
            },
        },
        "multi_start": {
            "num_initializations": len(runs),
            "selection_metric": "minimum_objective_value",
            "best_run_id": int(best_summary.run_id),
            "best_initialization_seed": int(best_summary.initialization_seed),
            "trials": [
                {
                    "run_id": int(summary.run_id),
                    "initialization_seed": int(summary.initialization_seed),
                    "initial_parameter_values": [
                        float(value) for value in summary.initial_parameter_values
                    ],
                    "objective_value": float(summary.objective_value),
                    "optimized_params": [
                        float(value) for value in summary.optimized_params
                    ],
                    "num_steps": int(summary.num_steps),
                }
                for summary in runs
            ],
        },
    }


def workflow_run_summary_from_payload(payload: Mapping[str, Any]) -> WorkflowRunSummary:
    """Rebuild one workflow summary from a stored JSON trial record."""
    return WorkflowRunSummary(
        run_id=int(payload["run_id"]),
        initialization_seed=int(payload["initialization_seed"]),
        initial_parameter_values=np.asarray(payload["initial_parameter_values"], dtype=float),
        objective_value=float(payload["objective_value"]),
        optimized_params=np.asarray(payload["optimized_params"], dtype=float),
        num_steps=int(payload["num_steps"]),
    )


def resolve_best_trial_payload(multi_start: Mapping[str, Any]) -> dict[str, Any]:
    """Return the selected best-trial payload from either search or completed schema."""
    best_trial = multi_start.get("best_trial")
    if isinstance(best_trial, Mapping):
        return dict(cast(Mapping[str, Any], best_trial))

    trials = cast(list[dict[str, Any]], multi_start["trials"])
    best_run_id = int(multi_start["best_run_id"])
    best_initialization_seed = multi_start.get("best_initialization_seed")
    for item in trials:
        if int(item["run_id"]) != best_run_id:
            continue
        if best_initialization_seed is not None and int(item["initialization_seed"]) != int(
            best_initialization_seed
        ):
            continue
        return dict(item)

    raise RuntimeError(
        "Could not resolve the selected best trial from the stored multi_start payload."
    )


def load_rq1_baseline_artifacts(root: Path) -> Rq1BaselineArtifacts:
    """Load the completed noiseless_HE baseline payload and decoded reusable artifacts."""
    baseline_path = noiseless_he_baseline_path(root)
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline file not found: {baseline_path}")

    payload = load_json(baseline_path)
    return Rq1BaselineArtifacts(
        baseline_payload=payload,
        hamiltonian=deserialize_sparse_pauli_op(payload["hamiltonian_terms"]),
        test_operators=deserialize_named_sparse_pauli_ops(payload["test_operators"]),
        circuit=deserialize_circuit_qpy_base64(payload["parameterized_circuit_qpy_base64"]),
    )


def build_search_phase_payload(
    *,
    root: Path,
    experiment_name: str,
    params: ExperimentCommonParams,
    baseline_payload: Mapping[str, Any],
    scenario_circuit: QuantumCircuit,
    ansatz_metadata: Mapping[str, Any] | None,
    best_summary: Mapping[str, Any] | None,
    trial_payloads: Sequence[Mapping[str, Any]],
    best_step_results,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the single-file intermediate payload saved after search completes."""
    payload: dict[str, Any] = {
        "experiment": experiment_name,
        "status": "search_completed",
        "seed": int(params.seed),
        "shots": int(params.shots),
        "basis_gates": list(params.basis_gates),
        "parallel_processes": int(params.parallel_processes),
        "hc_sigma_multiplier": float(params.hc_sigma_multiplier),
        "baseline_path": serialize_relative_path(
            noiseless_he_baseline_path(root),
            start=root,
        ),
        "exact_energy": float(baseline_payload["exact_energy"]),
        "hamiltonian_terms": baseline_payload["hamiltonian_terms"],
        "test_operators": baseline_payload["test_operators"],
        "parameterized_circuit_qpy_base64": serialize_circuit_qpy_base64(scenario_circuit),
        "ansatz": dict(baseline_payload["ansatz"] if ansatz_metadata is None else ansatz_metadata),
        "baseline": dict(baseline_payload),
        "buggy": {
            "completed_trials": int(len(trial_payloads)),
            "multi_start": {
                "num_initializations": int(NOISELESS_HE_CONFIG.num_initializations),
                "selection_metric": "minimum_objective_value",
                "best_trial": None if best_summary is None else dict(best_summary),
                "trials": [dict(item) for item in trial_payloads],
            },
            "best_step_results": serialize_step_results(best_step_results),
        },
        "initial_parameter_values": [
            float(value) for value in baseline_payload["initial_parameter_values"]
        ],
    }
    if extra_metadata:
        payload.update(dict(extra_metadata))
    return payload


def finalize_rq1_scenario_payload(
    *,
    payload: Mapping[str, Any],
    objective_hamiltonian: SparsePauliOp,
    scenario_circuit: QuantumCircuit,
    parameters: Sequence[Parameter],
    estimator: Estimator,
    estimator_builder: Callable[[int], Estimator],
    params: ExperimentCommonParams,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay HC diagnostics for the selected run and return the completed payload."""
    baseline = cast(dict[str, Any], payload["baseline"])
    buggy = cast(dict[str, Any], payload["buggy"])
    if "best_step_results" not in buggy:
        raise RuntimeError("buggy.best_step_results are required to replay HC diagnostics.")

    saved_hamiltonian = deserialize_sparse_pauli_op(baseline["hamiltonian_terms"])
    saved_test_operators = deserialize_named_sparse_pauli_ops(baseline["test_operators"])
    best_summary = workflow_run_summary_from_payload(
        resolve_best_trial_payload(cast(Mapping[str, Any], buggy["multi_start"]))
    )
    trial_summaries = [
        workflow_run_summary_from_payload(item)
        for item in cast(list[dict[str, Any]], buggy["multi_start"]["trials"])
    ]
    best_step_results = deserialize_step_results(
        cast(list[dict[str, Any]], buggy["best_step_results"])
    )

    transpile_options = build_workflow_transpile_options(
        params.basis_gates,
        best_summary.initialization_seed,
    )
    enriched = enrich_best_result(
        MultiStartSelection(
            runs=trial_summaries,
            best_summary=best_summary,
            best_result=VqaWorkflowResult(
                hamiltonian=objective_hamiltonian,
                optimizer_result=cast(Any, None),
                objective_value=float(best_summary.objective_value),
                optimized_params=np.asarray(best_summary.optimized_params, dtype=float).copy(),
                parameterized_circuit=scenario_circuit,
                final_circuit=scenario_circuit,
                step_results=best_step_results,
                final_oracle_report={},
            ),
        ),
        parameters=list(parameters),
        test_specs=build_problem_spec_with_reference_tests(
            objective_hamiltonian=objective_hamiltonian,
            test_reference_hamiltonian=saved_hamiltonian,
            pn_q=saved_test_operators["N"],
            s2_q=saved_test_operators["S^2"],
            enable_step_symmetry_checks=True,
        ).test_specs,
        estimator=estimator,
        transpile_options=dict(transpile_options),
        parallel_processes=compute_worker_processes(
            params.parallel_processes,
            len(best_step_results),
        ),
        estimator_builder=estimator_builder,
        seed=int(best_summary.initialization_seed),
    )

    completed_payload = {
        **payload,
        "status": "completed",
        "buggy": {
            **build_run_payload_from_runs(
                runs=trial_summaries,
                best_summary=best_summary,
                result=enriched,
            ),
            "best_step_results": serialize_step_results(best_step_results),
        },
    }
    if extra_metadata:
        completed_payload.update(dict(extra_metadata))
    return completed_payload
