from __future__ import annotations

import base64
from collections import deque
import io
import json
import multiprocessing as mp
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence, cast


def _bootstrap_import_paths() -> Path:
    root = Path(__file__).resolve().parents[3]
    for entry in (root / "src", root / "Experiment"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    return root


_REPO_ROOT = _bootstrap_import_paths()

import numpy as np
from qiskit import QuantumCircuit
from qiskit import qpy
from qiskit.circuit import Parameter
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import BackendSamplerV2, BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_algorithms.optimizers import COBYLA, SPSA, Optimizer
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.problems import ElectronicStructureProblem
from qiskit_nature.second_q.properties import AngularMomentum, ParticleNumber
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

from sot.experiment_runner import (
    InitialPointCandidate,
    MultiStartSelection,
    WorkflowRunSummary,
    enrich_best_result,
)
from sot.oracles import TestSpec
from sot.problem import ProblemSpec
from sot.trace_enrichment import (
    enrich_step_results_with_commutators,
    evaluate_final_oracle_report_for_params,
)
from sot.workflow import StepResult, VqaWorkflowResult

if TYPE_CHECKING:
    from sot.estimators.naive import NaivePauliEstimator


NO_BUG_VARIANT = "no_bug"
STATIC_HAMILTONIAN_VARIANT = "static_hamiltonian"
BUGGY_HAMILTONIAN_TERMS: list[tuple[str, float]] = [
    ("YYII", 3.0),
]
STATIC_HAMILTONIAN_SELECTION_SOURCE = (
    "hc_ac_perturbation_screening_single_term_noiseless_he_selected_yyii_3p0"
)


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
class InsertNoiseReplayProfile:
    name: str
    scale: float
    single_qubit_error_rate: float
    two_qubit_error_rate: float
    readout_error_matrix: list[list[float]]


@dataclass(frozen=True)
class InsertNoiseReplayContext:
    root: Path
    variant_name: str
    params: ExperimentCommonParams
    he_config: HeExperimentConfig
    baseline_path: Path
    baseline_payload: dict[str, Any]
    reference_hamiltonian: SparsePauliOp
    objective_hamiltonian: SparsePauliOp
    test_operators: dict[str, SparsePauliOp]
    problem_spec_enriched: ProblemSpec
    ansatz: QuantumCircuit
    parameters: list[Parameter]
    baseline_steps: list[StepResult]
    best_seed: int
    best_optimized_params: np.ndarray
    transpile_options: dict[str, Any]
    exact_energy_clean: float
    exact_energy_objective: float
    bug_terms: list[tuple[str, float]]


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


def resolve_repo_root() -> Path:
    return _REPO_ROOT


def ensure_import_paths(root: Path) -> None:
    for entry in (root / "src", root / "Experiment"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)


def load_common_params() -> ExperimentCommonParams:
    return ExperimentCommonParams()


def load_insert_noise_config() -> HeExperimentConfig:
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


def apply_he_experiment_config(
    params: ExperimentCommonParams,
    config: HeExperimentConfig,
) -> ExperimentCommonParams:
    return replace(
        params,
        initial_span=config.initial_span,
        optimizer_name=config.optimizer_name,
        optimizer_maxiter=config.optimizer_maxiter,
        spsa_termination_window=config.spsa_termination_window,
        spsa_termination_slope_tol=config.spsa_termination_slope_tol,
    )


def load_insert_noise_params() -> ExperimentCommonParams:
    return apply_he_experiment_config(load_common_params(), load_insert_noise_config())


def compute_worker_processes(
    parallel_processes: int,
    task_count: int,
) -> int:
    return max(1, min(int(parallel_processes), int(task_count)))


def build_he_ansatz(
    num_qubits: int,
    config: HeExperimentConfig,
) -> tuple[QuantumCircuit, list[Parameter]]:
    ansatz = TwoLocal(
        num_qubits=num_qubits,
        rotation_blocks=list(config.rotation_blocks),
        entanglement_blocks=config.entanglement_blocks,
        entanglement=config.entanglement,
        reps=config.reps,
        skip_final_rotation_layer=config.skip_final_rotation_layer,
    )
    return ansatz, list(ansatz.parameters)


def build_reference_he_ansatz(num_qubits: int) -> tuple[QuantumCircuit, list[Parameter]]:
    return build_he_ansatz(num_qubits, load_insert_noise_config())


def build_he_ansatz_metadata(
    config: HeExperimentConfig,
    *,
    num_parameters: int,
) -> dict[str, Any]:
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


def build_molecular_context(
    atom: str,
    basis: str,
    active_electrons: int,
    active_spatial_orbitals: int,
) -> MolecularContext:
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
        problem=problem,
        mapper=mapper,
        h_q=h_q,
        pn_q=pn_q,
        s2_q=s2_q,
    )


def build_test_specs(
    hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool = True,
) -> list[TestSpec]:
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
) -> ProblemSpec:
    return ProblemSpec(
        hamiltonian=hamiltonian,
        test_specs=build_test_specs(
            hamiltonian,
            pn_q,
            s2_q,
            enable_step_symmetry_checks=enable_step_symmetry_checks,
        ),
    )


def build_problem_spec_with_reference_tests(
    objective_hamiltonian: SparsePauliOp,
    test_reference_hamiltonian: SparsePauliOp,
    pn_q: SparsePauliOp,
    s2_q: SparsePauliOp,
    *,
    enable_step_symmetry_checks: bool,
) -> ProblemSpec:
    policy = (
        (lambda _loop_index: True)
        if enable_step_symmetry_checks
        else (lambda _loop_index: False)
    )
    return ProblemSpec(
        hamiltonian=objective_hamiltonian,
        test_specs=[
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
        ],
    )


def build_initial_parameter_values(
    num_parameters: int,
    seed: int,
    initial_span: tuple[float, float],
) -> np.ndarray:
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


def build_candidate_records(
    num_parameters: int,
    *,
    seed: int,
    initial_span: tuple[float, float],
    num_candidates: int,
) -> list[InitialPointCandidate]:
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


def make_fixed_hc_pass_policy(threshold: float) -> Callable[[float, float], bool]:
    return lambda exp_i_h_s, _standard_error: abs(float(exp_i_h_s)) <= float(threshold)


def build_optimizer(params: ExperimentCommonParams) -> Optimizer:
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


def build_workflow_transpile_options(
    basis_gates: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    return {
        "basis_gates": list(basis_gates),
        "seed_transpiler": int(seed),
    }


def build_statevector_estimator(_seed: int | None = None):
    from sot.estimators.statevector import StatevectorPauliEstimator

    return StatevectorPauliEstimator()


def build_naive_estimator(
    shots: int,
    parallel_processes: int,
    basis_gates: list[str],
    seed: int,
    sampler_builder: Callable[[int], BaseSamplerV2] | None = None,
) -> NaivePauliEstimator:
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


def build_insert_noise_reference_profile() -> InsertNoiseReplayProfile:
    return InsertNoiseReplayProfile(
        name="1x",
        scale=1.0,
        single_qubit_error_rate=0.0001,
        two_qubit_error_rate=0.001,
        readout_error_matrix=[[0.999, 0.001], [0.002, 0.998]],
    )


def format_insert_noise_scale_name(scale: float) -> str:
    numeric_scale = float(scale)
    if numeric_scale.is_integer():
        return f"{int(numeric_scale)}x"
    return f"{numeric_scale:g}x"


def build_scaled_insert_noise_profile(scale: float) -> InsertNoiseReplayProfile:
    reference = build_insert_noise_reference_profile()
    p01 = reference.readout_error_matrix[0][1] * float(scale)
    p10 = reference.readout_error_matrix[1][0] * float(scale)
    return InsertNoiseReplayProfile(
        name=format_insert_noise_scale_name(scale),
        scale=float(scale),
        single_qubit_error_rate=reference.single_qubit_error_rate * float(scale),
        two_qubit_error_rate=reference.two_qubit_error_rate * float(scale),
        readout_error_matrix=[[1.0 - p01, p01], [p10, 1.0 - p10]],
    )


def default_insert_noise_replay_profiles() -> list[InsertNoiseReplayProfile]:
    return [
        build_scaled_insert_noise_profile(0.0),
        build_scaled_insert_noise_profile(1.0),
        build_scaled_insert_noise_profile(2.0),
        build_scaled_insert_noise_profile(3.0),
        build_scaled_insert_noise_profile(4.0),
        build_scaled_insert_noise_profile(5.0),
        build_scaled_insert_noise_profile(6.0),
        build_scaled_insert_noise_profile(7.0),
        build_scaled_insert_noise_profile(8.0),
        build_scaled_insert_noise_profile(9.0),
        build_scaled_insert_noise_profile(10.0),
    ]


def serialize_insert_noise_replay_profile(
    profile: InsertNoiseReplayProfile,
) -> dict[str, Any]:
    return {
        "type": "scaled_depolarizing_readout",
        "name": profile.name,
        "scale": float(profile.scale),
        "single_qubit_error_rate": float(profile.single_qubit_error_rate),
        "two_qubit_error_rate": float(profile.two_qubit_error_rate),
        "readout_error_matrix": [
            [float(value) for value in row] for row in profile.readout_error_matrix
        ],
    }


def build_scaled_noise_model(profile: InsertNoiseReplayProfile) -> NoiseModel:
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(profile.single_qubit_error_rate, 1),
        ["sx"],
    )
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(profile.two_qubit_error_rate, 2),
        ["cx"],
    )
    noise_model.add_all_qubit_readout_error(ReadoutError(profile.readout_error_matrix))
    return noise_model


def build_scaled_noise_sampler_builder(
    profile: InsertNoiseReplayProfile,
) -> Callable[[int], BackendSamplerV2]:
    noise_model = build_scaled_noise_model(profile)

    def _build_sampler(worker_seed: int) -> BackendSamplerV2:
        backend = AerSimulator(
            method="density_matrix",
            noise_model=noise_model,
            seed_simulator=int(worker_seed),
        )
        return BackendSamplerV2(backend=backend)

    return _build_sampler


def build_scaled_noise_estimator(
    profile: InsertNoiseReplayProfile,
    seed: int,
    *,
    shots: int | None = None,
    parallel_processes: int | None = None,
    basis_gates: list[str] | None = None,
):
    params = load_common_params()
    return build_naive_estimator(
        shots=int(params.shots if shots is None else shots),
        parallel_processes=int(
            params.parallel_processes
            if parallel_processes is None
            else parallel_processes
        ),
        basis_gates=list(params.basis_gates if basis_gates is None else basis_gates),
        seed=int(seed),
        sampler_builder=build_scaled_noise_sampler_builder(profile),
    )


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def serialize_step_results(step_results: Sequence[StepResult]) -> list[dict[str, Any]]:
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
) -> list[StepResult]:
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


def serialize_sparse_pauli_op(op: SparsePauliOp) -> list[dict[str, float | str]]:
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
    return {
        name: serialize_sparse_pauli_op(operator)
        for name, operator in sorted(operators.items())
    }


def deserialize_sparse_pauli_op(
    payload: Sequence[Mapping[str, float | str]],
) -> SparsePauliOp:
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
    return {
        name: deserialize_sparse_pauli_op(operator_payload)
        for name, operator_payload in payload.items()
    }


def serialize_circuit_qpy_base64(circuit: Any) -> str:
    with io.BytesIO() as buffer:
        qpy.dump(circuit, buffer)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def deserialize_circuit_qpy_base64(payload: str) -> Any:
    with io.BytesIO(base64.b64decode(payload.encode("ascii"))) as buffer:
        programs = qpy.load(buffer)
    if len(programs) != 1:
        raise ValueError("Serialized QPY payload must contain exactly one circuit.")
    return programs[0]


def build_run_trace_payload(
    result: Any,
    hc_operator_name: str = "N",
) -> dict[str, Any]:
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


def build_run_payload_from_runs(
    *,
    runs: Sequence[WorkflowRunSummary],
    best_summary: WorkflowRunSummary,
    result: VqaWorkflowResult,
) -> dict[str, Any]:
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


def build_insert_noise_static_buggy_hamiltonian(
    reference_hamiltonian: SparsePauliOp,
) -> tuple[SparsePauliOp, list[tuple[str, float]]]:
    """Build the selected static-Hamiltonian objective from one perturbation term."""
    perturbation = SparsePauliOp.from_list(BUGGY_HAMILTONIAN_TERMS).simplify()
    objective_hamiltonian = (reference_hamiltonian + perturbation).simplify()
    return objective_hamiltonian, list(BUGGY_HAMILTONIAN_TERMS)


def serialize_relative_path(path: Path, *, start: Path) -> str:
    return Path(os.path.relpath(path, start=start)).as_posix()


def insert_noise_root(root: Path) -> Path:
    return root / "Experiment" / "fault_detection" / "insert_noise"


def insert_noise_variant_root(root: Path, variant_name: str) -> Path:
    return insert_noise_root(root) / variant_name


def insert_noise_variant_baseline_path(root: Path, variant_name: str) -> Path:
    return insert_noise_variant_root(root, variant_name) / "baseline" / "experiment.json"


def insert_noise_variant_replay_path(
    root: Path,
    variant_name: str,
    profile_name: str,
) -> Path:
    return (
        insert_noise_variant_root(root, variant_name)
        / f"{profile_name}_noise_replay"
        / "experiment.json"
    )


def insert_noise_baseline_path(root: Path) -> Path:
    return insert_noise_variant_baseline_path(root, NO_BUG_VARIANT)


def insert_noise_replay_path(root: Path, profile_name: str) -> Path:
    return insert_noise_variant_replay_path(root, NO_BUG_VARIANT, profile_name)


def insert_noise_static_hamiltonian_root(root: Path) -> Path:
    return insert_noise_variant_root(root, STATIC_HAMILTONIAN_VARIANT)


def insert_noise_static_hamiltonian_baseline_path(root: Path) -> Path:
    return insert_noise_variant_baseline_path(root, STATIC_HAMILTONIAN_VARIANT)


def build_insert_noise_static_hamiltonian_baseline_path(root: Path) -> Path:
    return insert_noise_static_hamiltonian_baseline_path(root)


def insert_noise_static_hamiltonian_replay_path(root: Path, profile_name: str) -> Path:
    return insert_noise_variant_replay_path(root, STATIC_HAMILTONIAN_VARIANT, profile_name)


def build_insert_noise_static_hamiltonian_replay_path(
    root: Path,
    profile_name: str,
) -> Path:
    return insert_noise_static_hamiltonian_replay_path(root, profile_name)


def load_completed_insert_noise_baseline(
    root: Path,
    *,
    variant_name: str = NO_BUG_VARIANT,
) -> dict[str, Any]:
    baseline_path = insert_noise_variant_baseline_path(root, variant_name)
    baseline = load_json(baseline_path)
    if baseline.get("status") != "completed":
        raise RuntimeError(f"Baseline result must be completed: {baseline_path}")
    return baseline


def load_completed_insert_noise_static_hamiltonian_baseline(root: Path) -> dict[str, Any]:
    return load_completed_insert_noise_baseline(root, variant_name=STATIC_HAMILTONIAN_VARIANT)


def load_reference_insert_noise_replay(root: Path, profile_name: str) -> dict[str, Any]:
    replay_path = insert_noise_replay_path(root, profile_name)
    payload = load_json(replay_path)
    if payload.get("status") != "completed":
        raise RuntimeError(f"Reference insert-noise replay must be completed: {replay_path}")
    return payload


def _build_insert_noise_replay_context(
    root: Path,
    *,
    variant_name: str,
) -> InsertNoiseReplayContext:
    params = load_common_params()
    he_config = load_insert_noise_config()
    baseline_path = insert_noise_variant_baseline_path(root, variant_name)
    baseline = load_completed_insert_noise_baseline(root, variant_name=variant_name)

    if variant_name == STATIC_HAMILTONIAN_VARIANT:
        reference_hamiltonian = deserialize_sparse_pauli_op(
            baseline["reference_hamiltonian_terms"]
        )
        objective_hamiltonian = deserialize_sparse_pauli_op(
            baseline["objective_hamiltonian_terms"]
        )
        exact_energy_clean = float(baseline["exact_energy_clean"])
        exact_energy_objective = float(baseline["exact_energy_buggy"])
        bug_terms = [
            (str(item["label"]), float(item["coeff"]))
            for item in baseline["bug_terms"]
        ]
    else:
        objective_hamiltonian = deserialize_sparse_pauli_op(baseline["hamiltonian_terms"])
        reference_hamiltonian = objective_hamiltonian
        exact_energy_clean = float(baseline["exact_energy"])
        exact_energy_objective = float(baseline["exact_energy"])
        bug_terms = []

    test_operators = deserialize_named_sparse_pauli_ops(baseline["test_operators"])
    ansatz = cast(
        QuantumCircuit,
        deserialize_circuit_qpy_base64(baseline["parameterized_circuit_qpy_base64"]),
    )
    parameters = list(ansatz.parameters)
    problem_spec_enriched = build_problem_spec_with_reference_tests(
        objective_hamiltonian=objective_hamiltonian,
        test_reference_hamiltonian=reference_hamiltonian,
        pn_q=test_operators["N"],
        s2_q=test_operators["S^2"],
        enable_step_symmetry_checks=True,
    )
    best_seed = int(baseline["initialization_seed"])
    best_optimized_params = np.asarray(baseline["optimized_params"], dtype=float)
    return InsertNoiseReplayContext(
        root=root,
        variant_name=variant_name,
        params=params,
        he_config=he_config,
        baseline_path=baseline_path,
        baseline_payload=baseline,
        reference_hamiltonian=reference_hamiltonian,
        objective_hamiltonian=objective_hamiltonian,
        test_operators=test_operators,
        problem_spec_enriched=problem_spec_enriched,
        ansatz=ansatz,
        parameters=parameters,
        baseline_steps=deserialize_step_results(baseline["best_step_results"]),
        best_seed=best_seed,
        best_optimized_params=best_optimized_params,
        transpile_options=build_workflow_transpile_options(params.basis_gates, best_seed),
        exact_energy_clean=exact_energy_clean,
        exact_energy_objective=exact_energy_objective,
        bug_terms=bug_terms,
    )


def build_insert_noise_replay_context(root: Path) -> InsertNoiseReplayContext:
    return _build_insert_noise_replay_context(root, variant_name=NO_BUG_VARIANT)


def build_insert_noise_static_hamiltonian_replay_context(
    root: Path,
) -> InsertNoiseReplayContext:
    return _build_insert_noise_replay_context(
        root,
        variant_name=STATIC_HAMILTONIAN_VARIANT,
    )


def _replay_objective_step_serial(
    step: StepResult,
    *,
    parameterized_circuit: QuantumCircuit,
    parameters: list[Parameter],
    hamiltonian: SparsePauliOp,
    estimator: Any,
    test_spec_names: list[str],
) -> StepResult:
    bind_map = dict(
        zip(
            parameters,
            np.asarray(step.parameter_values, dtype=float),
            strict=True,
        )
    )
    circuit = parameterized_circuit.assign_parameters(bind_map, inplace=False)
    objective_stats = estimator.expectation_sparse_pauli_list_stats(
        circuit,
        [hamiltonian],
    )[0]
    empty_i_h_s_values = {name: None for name in test_spec_names}
    empty_i_h_s_standard_errors = {name: None for name in test_spec_names}
    return StepResult(
        loop_index=int(step.loop_index),
        objective_value=float(np.real_if_close(objective_stats.exp)),
        parameter_values=np.asarray(step.parameter_values, dtype=float).copy(),
        i_h_s_values=empty_i_h_s_values,
        i_h_s_standard_errors=empty_i_h_s_standard_errors,
    )


def _replay_objective_step_worker(
    task: tuple[Any, Any, Any, Any, Callable[[int], Any], int, list[str]],
) -> StepResult:
    (
        step,
        parameterized_circuit,
        parameters,
        hamiltonian,
        estimator_builder,
        worker_seed,
        test_spec_names,
    ) = task
    estimator = estimator_builder(int(worker_seed))
    return _replay_objective_step_serial(
        step,
        parameterized_circuit=parameterized_circuit,
        parameters=parameters,
        hamiltonian=hamiltonian,
        estimator=estimator,
        test_spec_names=test_spec_names,
    )


def build_insert_noise_baseline_payload(
    *,
    params: ExperimentCommonParams,
    he_config: HeExperimentConfig,
    scenario_circuit: QuantumCircuit,
    hamiltonian: SparsePauliOp,
    test_operators: Mapping[str, SparsePauliOp],
    exact_energy: float,
    runs: Sequence[WorkflowRunSummary],
    best_summary: WorkflowRunSummary,
    result: VqaWorkflowResult,
) -> dict[str, Any]:
    return {
        "experiment": "insert-noise-baseline",
        "status": "completed",
        "seed": int(params.seed),
        "shots": int(params.shots),
        "basis_gates": list(params.basis_gates),
        "parallel_processes": int(params.parallel_processes),
        "hc_sigma_multiplier": float(params.hc_sigma_multiplier),
        "ansatz": build_he_ansatz_metadata(
            he_config,
            num_parameters=scenario_circuit.num_parameters,
        ),
        "parameterized_circuit_qpy_base64": serialize_circuit_qpy_base64(scenario_circuit),
        "hamiltonian_terms": serialize_sparse_pauli_op(hamiltonian),
        "test_operators": serialize_named_sparse_pauli_ops(dict(test_operators)),
        "exact_energy": float(exact_energy),
        **build_run_payload_from_runs(
            runs=runs,
            best_summary=best_summary,
            result=result,
        ),
        "completed_trials": int(len(runs)),
        "best_step_results": serialize_step_results(result.step_results),
    }


def build_insert_noise_static_hamiltonian_baseline_payload(
    *,
    params: ExperimentCommonParams,
    he_config: HeExperimentConfig,
    scenario_circuit: QuantumCircuit,
    reference_hamiltonian: SparsePauliOp,
    objective_hamiltonian: SparsePauliOp,
    test_operators: Mapping[str, SparsePauliOp],
    exact_energy_clean: float,
    exact_energy_buggy: float,
    bug_terms: list[tuple[str, float]],
    runs: Sequence[WorkflowRunSummary],
    best_summary: WorkflowRunSummary,
    result: VqaWorkflowResult,
) -> dict[str, Any]:
    return {
        "experiment": "insert-noise-static-hamiltonian-baseline",
        "status": "completed",
        "seed": int(params.seed),
        "shots": int(params.shots),
        "basis_gates": list(params.basis_gates),
        "parallel_processes": int(params.parallel_processes),
        "hc_sigma_multiplier": float(params.hc_sigma_multiplier),
        "ansatz": build_he_ansatz_metadata(
            he_config,
            num_parameters=scenario_circuit.num_parameters,
        ),
        "parameterized_circuit_qpy_base64": serialize_circuit_qpy_base64(scenario_circuit),
        "reference_hamiltonian_terms": serialize_sparse_pauli_op(reference_hamiltonian),
        "objective_hamiltonian_terms": serialize_sparse_pauli_op(objective_hamiltonian),
        "test_operators": serialize_named_sparse_pauli_ops(dict(test_operators)),
        "bug_terms": [
            {"label": label, "coeff": float(coeff)}
            for label, coeff in bug_terms
        ],
        "selected_perturbation_terms": [
            {"label": label, "coeff": float(coeff)}
            for label, coeff in bug_terms
        ],
        "selection_source": STATIC_HAMILTONIAN_SELECTION_SOURCE,
        "exact_energy": float(exact_energy_buggy),
        "exact_energy_buggy": float(exact_energy_buggy),
        "exact_energy_clean": float(exact_energy_clean),
        **build_run_payload_from_runs(
            runs=runs,
            best_summary=best_summary,
            result=result,
        ),
        "completed_trials": int(len(runs)),
        "best_step_results": serialize_step_results(result.step_results),
        "reference_family": NO_BUG_VARIANT,
    }


def build_insert_noise_replay_payload(
    replay_context: InsertNoiseReplayContext,
    *,
    replayed_result: Any,
    experiment_name: str,
    noise_model: Mapping[str, Any],
) -> dict[str, Any]:
    n_payload = build_run_trace_payload(replayed_result, hc_operator_name="N")
    s2_payload = build_run_trace_payload(replayed_result, hc_operator_name="S^2")
    baseline = replay_context.baseline_payload

    payload = {
        "experiment": experiment_name,
        "status": "completed",
        "seed": replay_context.params.seed,
        "shots": replay_context.params.shots,
        "basis_gates": list(replay_context.params.basis_gates),
        "parallel_processes": replay_context.params.parallel_processes,
        "hc_sigma_multiplier": replay_context.params.hc_sigma_multiplier,
        "noise_model": dict(noise_model),
        "source_baseline_path": serialize_relative_path(
            replay_context.baseline_path,
            start=replay_context.root,
        ),
        "test_operators": serialize_named_sparse_pauli_ops(replay_context.test_operators),
        "parameterized_circuit_qpy_base64": serialize_circuit_qpy_base64(
            replay_context.ansatz
        ),
        "ansatz": dict(baseline["ansatz"]),
        "initialization_seed": replay_context.best_seed,
        "initial_parameter_values": list(baseline["initial_parameter_values"]),
        "optimized_params": [
            float(value) for value in replay_context.best_optimized_params
        ],
        "objective_value": float(replayed_result.objective_value),
        "num_steps": int(n_payload["num_steps"]),
        "indices": list(n_payload["indices"]),
        "objective_values": list(n_payload["objective_values"]),
        "parameter_values": list(n_payload["parameter_values"]),
        "final_oracle_report_text": n_payload["final_oracle_report_text"],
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
        "completed_trials": int(
            baseline.get(
                "completed_trials",
                len(baseline["multi_start"]["trials"]),
            )
        ),
        "multi_start": dict(baseline["multi_start"]),
        "best_step_results": serialize_step_results(replayed_result.step_results),
    }

    if replay_context.variant_name == STATIC_HAMILTONIAN_VARIANT:
        payload.update(
            {
                "reference_hamiltonian_terms": serialize_sparse_pauli_op(
                    replay_context.reference_hamiltonian
                ),
                "objective_hamiltonian_terms": serialize_sparse_pauli_op(
                    replay_context.objective_hamiltonian
                ),
                "bug_terms": [dict(item) for item in baseline["bug_terms"]],
                "selected_perturbation_terms": list(
                    baseline.get(
                        "selected_perturbation_terms",
                        baseline["bug_terms"],
                    )
                ),
                "selection_source": baseline.get(
                    "selection_source",
                    STATIC_HAMILTONIAN_SELECTION_SOURCE,
                ),
                "exact_energy": float(replay_context.exact_energy_objective),
                "exact_energy_buggy": float(replay_context.exact_energy_objective),
                "exact_energy_clean": float(replay_context.exact_energy_clean),
                "reference_family": NO_BUG_VARIANT,
            }
        )
    else:
        payload.update(
            {
                "hamiltonian_terms": serialize_sparse_pauli_op(
                    replay_context.objective_hamiltonian
                ),
                "exact_energy": float(replay_context.exact_energy_objective),
            }
        )

    return payload


def _replay_insert_noise_variant_baseline(
    replay_context: InsertNoiseReplayContext,
    *,
    objective_estimator: Any,
    objective_estimator_builder: Callable[[int], Any],
    trace_estimator: Any,
    trace_estimator_builder: Callable[..., Any],
    final_estimator: Any,
    result_path: Path,
    experiment_name: str,
    noise_model: Mapping[str, Any],
    replay_parallel_processes: int,
) -> dict[str, Any]:
    test_spec_names = [
        spec.name for spec in replay_context.problem_spec_enriched.test_specs
    ]
    replay_worker_count = compute_worker_processes(
        replay_parallel_processes,
        len(replay_context.baseline_steps),
    )

    if replay_worker_count <= 1:
        replayed_steps = [
            _replay_objective_step_serial(
                step,
                parameterized_circuit=replay_context.ansatz,
                parameters=replay_context.parameters,
                hamiltonian=replay_context.objective_hamiltonian,
                estimator=objective_estimator,
                test_spec_names=test_spec_names,
            )
            for step in replay_context.baseline_steps
        ]
    else:
        tasks = [
            (
                step,
                replay_context.ansatz,
                list(replay_context.parameters),
                replay_context.objective_hamiltonian,
                objective_estimator_builder,
                replay_context.best_seed + index,
                test_spec_names,
            )
            for index, step in enumerate(replay_context.baseline_steps)
        ]
        chunksize = max(1, len(tasks) // replay_worker_count)
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=replay_worker_count) as pool:
            replayed_steps = pool.map(
                _replay_objective_step_worker,
                tasks,
                chunksize=chunksize,
            )
        replayed_steps.sort(key=lambda step: int(step.loop_index))

    enriched_steps = enrich_step_results_with_commutators(
        replayed_steps,
        parameterized_circuit=replay_context.ansatz,
        parameters=replay_context.parameters,
        hamiltonian=replay_context.reference_hamiltonian,
        test_specs=replay_context.problem_spec_enriched.test_specs,
        estimator=trace_estimator,
        transpile_options=replay_context.transpile_options,
        parallel_processes=replay_worker_count,
        estimator_builder=trace_estimator_builder,
        seed=replay_context.best_seed,
    )
    final_oracle_report = evaluate_final_oracle_report_for_params(
        parameterized_circuit=replay_context.ansatz,
        parameters=replay_context.parameters,
        parameter_values=replay_context.best_optimized_params,
        hamiltonian=replay_context.reference_hamiltonian,
        test_specs=replay_context.problem_spec_enriched.test_specs,
        estimator=final_estimator,
        transpile_options=replay_context.transpile_options,
    )
    bound_final = replay_context.ansatz.assign_parameters(
        dict(
            zip(
                replay_context.parameters,
                replay_context.best_optimized_params,
                strict=True,
            )
        ),
        inplace=False,
    )
    final_objective_stats = final_estimator.expectation_sparse_pauli_list_stats(
        bound_final,
        [replay_context.objective_hamiltonian],
    )[0]
    replayed_result = SimpleNamespace(
        objective_value=float(np.real_if_close(final_objective_stats.exp)),
        step_results=enriched_steps,
        final_oracle_report=final_oracle_report,
    )

    payload = build_insert_noise_replay_payload(
        replay_context,
        replayed_result=replayed_result,
        experiment_name=experiment_name,
        noise_model=noise_model,
    )
    save_json(result_path, payload)
    return payload


def replay_insert_noise_baseline(
    replay_context: InsertNoiseReplayContext,
    *,
    objective_estimator: Any,
    objective_estimator_builder: Callable[[int], Any],
    trace_estimator: Any,
    trace_estimator_builder: Callable[..., Any],
    final_estimator: Any,
    result_path: Path,
    experiment_name: str,
    noise_model: Mapping[str, Any],
    replay_parallel_processes: int,
) -> dict[str, Any]:
    return _replay_insert_noise_variant_baseline(
        replay_context,
        objective_estimator=objective_estimator,
        objective_estimator_builder=objective_estimator_builder,
        trace_estimator=trace_estimator,
        trace_estimator_builder=trace_estimator_builder,
        final_estimator=final_estimator,
        result_path=result_path,
        experiment_name=experiment_name,
        noise_model=noise_model,
        replay_parallel_processes=replay_parallel_processes,
    )


def replay_insert_noise_static_hamiltonian_baseline(
    replay_context: InsertNoiseReplayContext,
    *,
    objective_estimator: Any,
    objective_estimator_builder: Callable[[int], Any],
    trace_estimator: Any,
    trace_estimator_builder: Callable[..., Any],
    final_estimator: Any,
    result_path: Path,
    experiment_name: str,
    noise_model: Mapping[str, Any],
    replay_parallel_processes: int,
) -> dict[str, Any]:
    return _replay_insert_noise_variant_baseline(
        replay_context,
        objective_estimator=objective_estimator,
        objective_estimator_builder=objective_estimator_builder,
        trace_estimator=trace_estimator,
        trace_estimator_builder=trace_estimator_builder,
        final_estimator=final_estimator,
        result_path=result_path,
        experiment_name=experiment_name,
        noise_model=noise_model,
        replay_parallel_processes=replay_parallel_processes,
    )


__all__ = [
    "BUGGY_HAMILTONIAN_TERMS",
    "ExperimentCommonParams",
    "HeExperimentConfig",
    "InsertNoiseReplayContext",
    "InsertNoiseReplayProfile",
    "MolecularContext",
    "NO_BUG_VARIANT",
    "STATIC_HAMILTONIAN_VARIANT",
    "STATIC_HAMILTONIAN_SELECTION_SOURCE",
    "apply_he_experiment_config",
    "build_candidate_records",
    "build_molecular_context",
    "build_he_ansatz",
    "build_he_ansatz_metadata",
    "build_initial_parameter_candidates",
    "build_initial_parameter_values",
    "build_insert_noise_baseline_payload",
    "build_insert_noise_replay_context",
    "build_insert_noise_reference_profile",
    "build_insert_noise_static_buggy_hamiltonian",
    "build_insert_noise_static_hamiltonian_baseline_path",
    "build_insert_noise_static_hamiltonian_baseline_payload",
    "build_insert_noise_static_hamiltonian_replay_context",
    "build_insert_noise_static_hamiltonian_replay_path",
    "build_optimizer",
    "build_problem_spec",
    "build_problem_spec_with_reference_tests",
    "build_reference_he_ansatz",
    "build_run_payload_from_runs",
    "build_run_trace_payload",
    "build_scaled_insert_noise_profile",
    "build_scaled_noise_estimator",
    "build_scaled_noise_model",
    "build_scaled_noise_sampler_builder",
    "build_statevector_estimator",
    "build_test_specs",
    "build_workflow_transpile_options",
    "compute_worker_processes",
    "default_insert_noise_replay_profiles",
    "deserialize_circuit_qpy_base64",
    "deserialize_named_sparse_pauli_ops",
    "deserialize_sparse_pauli_op",
    "deserialize_step_results",
    "ensure_import_paths",
    "enrich_best_result",
    "format_insert_noise_scale_name",
    "insert_noise_baseline_path",
    "insert_noise_replay_path",
    "insert_noise_root",
    "insert_noise_static_hamiltonian_baseline_path",
    "insert_noise_static_hamiltonian_replay_path",
    "insert_noise_static_hamiltonian_root",
    "insert_noise_variant_baseline_path",
    "insert_noise_variant_replay_path",
    "insert_noise_variant_root",
    "load_common_params",
    "load_completed_insert_noise_baseline",
    "load_completed_insert_noise_static_hamiltonian_baseline",
    "load_insert_noise_config",
    "load_insert_noise_params",
    "load_json",
    "load_reference_insert_noise_replay",
    "make_fixed_hc_pass_policy",
    "replay_insert_noise_baseline",
    "replay_insert_noise_static_hamiltonian_baseline",
    "resolve_repo_root",
    "save_json",
    "serialize_relative_path",
    "serialize_circuit_qpy_base64",
    "serialize_insert_noise_replay_profile",
    "serialize_named_sparse_pauli_ops",
    "serialize_sparse_pauli_op",
    "serialize_step_results",
]
