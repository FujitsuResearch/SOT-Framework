from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

from .estimator import Estimator
from .oracles import TestSpec
from .trace_enrichment import (
    EstimatorBuilder,
    enrich_step_results_with_commutators,
    evaluate_final_oracle_report_for_params,
)
from .workflow import VqaWorkflow, VqaWorkflowResult


@dataclass(frozen=True)
class InitialPointCandidate:
    """One deterministic multi-start candidate."""

    run_id: int
    initialization_seed: int
    initial_parameter_values: np.ndarray


@dataclass(frozen=True)
class WorkflowRunSummary:
    """Compact summary for one workflow execution."""

    run_id: int
    initialization_seed: int
    initial_parameter_values: np.ndarray
    objective_value: float
    optimized_params: np.ndarray
    num_steps: int


@dataclass(frozen=True)
class MultiStartSelection:
    """Result of one multi-start sweep."""

    runs: list[WorkflowRunSummary]
    best_summary: WorkflowRunSummary
    best_result: VqaWorkflowResult


def run_multistart(
    candidates: Sequence[InitialPointCandidate],
    workflow_builder: Callable[[np.ndarray, int], VqaWorkflow],
    *,
    progress_callback: Callable[[WorkflowRunSummary], None] | None = None,
) -> MultiStartSelection:
    """Run one workflow per initial-point candidate and return the best result."""
    if not candidates:
        raise ValueError("candidates must be non-empty.")

    runs: list[WorkflowRunSummary] = []
    best_result: VqaWorkflowResult | None = None
    best_summary: WorkflowRunSummary | None = None

    for candidate in candidates:
        workflow = workflow_builder(
            np.asarray(candidate.initial_parameter_values, dtype=float),
            int(candidate.initialization_seed),
        )
        result = workflow.run(callback=None)
        summary = WorkflowRunSummary(
            run_id=int(candidate.run_id),
            initialization_seed=int(candidate.initialization_seed),
            initial_parameter_values=np.asarray(
                candidate.initial_parameter_values, dtype=float
            ).copy(),
            objective_value=float(result.objective_value),
            optimized_params=np.asarray(result.optimized_params, dtype=float).copy(),
            num_steps=len(result.step_results),
        )
        runs.append(summary)
        if progress_callback is not None:
            progress_callback(summary)
        if best_summary is None or summary.objective_value < best_summary.objective_value:
            best_summary = summary
            best_result = result

    if best_result is None or best_summary is None:
        raise RuntimeError("No workflow result was produced.")

    return MultiStartSelection(
        runs=runs,
        best_summary=best_summary,
        best_result=best_result,
    )


def enrich_best_result(
    selection: MultiStartSelection,
    *,
    parameters,
    test_specs: Sequence[TestSpec],
    estimator: Estimator,
    transpile_options: dict[str, object] | None = None,
    parallel_processes: int = 1,
    estimator_builder: EstimatorBuilder | None = None,
    seed: int = 0,
    mp_start_method: str = "fork",
) -> VqaWorkflowResult:
    """Return a copy of the best result with commutator traces recomputed."""
    best = selection.best_result
    enriched_steps = enrich_step_results_with_commutators(
        best.step_results,
        parameterized_circuit=best.parameterized_circuit,
        parameters=parameters,
        hamiltonian=best.hamiltonian,
        test_specs=test_specs,
        estimator=estimator,
        transpile_options=transpile_options,
        parallel_processes=parallel_processes,
        estimator_builder=estimator_builder,
        seed=seed,
        mp_start_method=mp_start_method,
    )
    final_oracle_report = evaluate_final_oracle_report_for_params(
        parameterized_circuit=best.parameterized_circuit,
        parameters=parameters,
        parameter_values=best.optimized_params,
        hamiltonian=best.hamiltonian,
        test_specs=test_specs,
        estimator=estimator,
        transpile_options=transpile_options,
    )
    return replace(
        best,
        step_results=enriched_steps,
        final_oracle_report=final_oracle_report,
    )
