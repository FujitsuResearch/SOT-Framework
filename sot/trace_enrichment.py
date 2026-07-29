from __future__ import annotations

import multiprocessing as mp
from dataclasses import replace
from typing import Callable, Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.parameter import Parameter

from .estimator import Estimator
from .oracles import OracleCheckRecord, SymmetryOracleTester, TestSpec
from .workflow import StepResult


EstimatorBuilder = Callable[[int], Estimator]


def _enrich_step_results_serial(
    step_results: Sequence[StepResult],
    *,
    parameterized_circuit: QuantumCircuit,
    parameters: Sequence[Parameter],
    hamiltonian,
    test_specs: Sequence[TestSpec],
    estimator: Estimator,
) -> list[StepResult]:
    """Recompute commutators for saved optimizer steps in one process."""
    active_specs = [spec for spec in test_specs if spec.symmetry_check_policy]
    enriched: list[StepResult] = []
    for step in step_results:
        loop_index = int(step.loop_index)
        enabled_specs = [
            spec for spec in active_specs if bool(spec.symmetry_check_policy(loop_index))
        ]
        i_h_s_values = {spec.name: None for spec in test_specs}
        i_h_s_standard_errors = {spec.name: None for spec in test_specs}

        if enabled_specs:
            bound = _bind_step_circuit(
                parameterized_circuit, parameters, step.parameter_values
            )
            commutator_stats = estimator.commutator_i_stats(
                bound,
                hamiltonian,
                [spec.op for spec in enabled_specs],
            )
            for spec, stats in zip(enabled_specs, commutator_stats, strict=True):
                i_h_s_values[spec.name] = float(stats.exp_i_h_s)
                i_h_s_standard_errors[spec.name] = float(stats.standard_error)

        enriched.append(
            replace(
                step,
                i_h_s_values=i_h_s_values,
                i_h_s_standard_errors=i_h_s_standard_errors,
            )
        )

    return enriched


def _enabled_specs_for_step(
    loop_index: int,
    test_specs: Sequence[TestSpec],
) -> list[tuple[str, object]]:
    """Return serializable (name, operator) pairs enabled for one step."""
    enabled: list[tuple[str, object]] = []
    for spec in test_specs:
        if spec.symmetry_check_policy and bool(spec.symmetry_check_policy(loop_index)):
            enabled.append((spec.name, spec.op))
    return enabled


def _parallel_enrich_step(task: tuple[
    StepResult,
    list[str],
    list[tuple[str, object]],
    QuantumCircuit,
    Sequence[Parameter],
    object,
    EstimatorBuilder,
    int,
]) -> StepResult:
    """Worker entry point for parallel step-trace enrichment."""
    (
        step,
        test_spec_names,
        enabled_specs,
        parameterized_circuit,
        parameters,
        hamiltonian,
        estimator_builder,
        worker_seed,
    ) = task
    estimator = estimator_builder(worker_seed)
    i_h_s_values = {name: None for name in test_spec_names}
    i_h_s_standard_errors = {name: None for name in test_spec_names}

    if enabled_specs:
        bound = _bind_step_circuit(
            parameterized_circuit, parameters, step.parameter_values
        )
        commutator_stats = estimator.commutator_i_stats(
            bound,
            hamiltonian,
            [op for _, op in enabled_specs],
        )
        for (name, _op), stats in zip(enabled_specs, commutator_stats, strict=True):
            i_h_s_values[name] = float(stats.exp_i_h_s)
            i_h_s_standard_errors[name] = float(stats.standard_error)

    return replace(
        step,
        i_h_s_values=i_h_s_values,
        i_h_s_standard_errors=i_h_s_standard_errors,
    )


def _bind_step_circuit(
    parameterized_circuit: QuantumCircuit,
    parameters: Sequence[Parameter],
    parameter_values: Sequence[float],
) -> QuantumCircuit:
    """Bind one optimizer parameter vector to the parameterized circuit."""
    values = np.asarray(parameter_values, dtype=float)
    bind_map = dict(zip(parameters, values, strict=True))
    return parameterized_circuit.assign_parameters(bind_map, inplace=False)


def enrich_step_results_with_commutators(
    step_results: Sequence[StepResult],
    parameterized_circuit: QuantumCircuit,
    parameters: Sequence[Parameter],
    hamiltonian,
    test_specs: Sequence[TestSpec],
    estimator: Estimator,
    transpile_options: dict[str, object] | None = None,
    parallel_processes: int = 1,
    estimator_builder: EstimatorBuilder | None = None,
    seed: int = 0,
    mp_start_method: str = "fork",
) -> list[StepResult]:
    """Recompute step commutators from saved parameter histories."""
    circuit = parameterized_circuit
    if transpile_options is not None:
        circuit = transpile(circuit, **transpile_options)
    if parallel_processes <= 1:
        return _enrich_step_results_serial(
            step_results,
            parameterized_circuit=circuit,
            parameters=parameters,
            hamiltonian=hamiltonian,
            test_specs=test_specs,
            estimator=estimator,
        )

    if estimator_builder is None:
        raise ValueError(
            "estimator_builder is required when parallel_processes > 1."
        )

    test_spec_names = [spec.name for spec in test_specs]
    worker_count = max(1, min(int(parallel_processes), len(step_results)))
    tasks = [
        (
            step,
            test_spec_names,
            _enabled_specs_for_step(int(step.loop_index), test_specs),
            circuit,
            list(parameters),
            hamiltonian,
            estimator_builder,
            int(seed) + index,
        )
        for index, step in enumerate(step_results)
    ]
    ctx = mp.get_context(mp_start_method)
    chunksize = max(1, len(tasks) // worker_count)
    with ctx.Pool(processes=worker_count) as pool:
        enriched = pool.map(_parallel_enrich_step, tasks, chunksize=chunksize)
    enriched.sort(key=lambda step: int(step.loop_index))
    return enriched


def evaluate_final_oracle_report_for_params(
    parameterized_circuit: QuantumCircuit,
    parameters: Sequence[Parameter],
    parameter_values: Sequence[float],
    hamiltonian,
    test_specs: Sequence[TestSpec],
    estimator: Estimator,
    transpile_options: dict[str, object] | None = None,
) -> dict[str, OracleCheckRecord]:
    """Evaluate the final oracle report for one parameter vector."""
    circuit = parameterized_circuit
    if transpile_options is not None:
        circuit = transpile(circuit, **transpile_options)
    bound = _bind_step_circuit(circuit, parameters, parameter_values)
    tester = SymmetryOracleTester(
        hamiltonian=hamiltonian,
        test_specs=list(test_specs),
        estimator=estimator,
    )
    return tester.check_oracles(bound)
