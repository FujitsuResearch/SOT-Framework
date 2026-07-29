from __future__ import annotations

from qiskit import QuantumCircuit

from common import build_measurement_transpile_options, load_rq1_params
from sot.estimators.naive import NaivePauliEstimator


class AllZeroMeasurementBuggyEstimator(NaivePauliEstimator):
    """Naive estimator with an intentional all-zero measurement readout bug."""

    # Bug site: every measurement circuit returns the all-zero bitstring,
    # regardless of the actual quantum state or rotated measurement basis.

    def __init__(self, *, shots: int, seed: int, parallel_processes: int) -> None:
        super().__init__(
            shots=shots,
            seed=seed,
            parallel_processes=parallel_processes,
            measurement_transpile_options=build_measurement_transpile_options(
                ["cx", "rz", "sx"],
                seed,
            ),
        )

    def _run_sampler_counts(
        self,
        circuit: QuantumCircuit,
    ) -> dict[str, int]:
        """Return counts corrupted so every shot reports the zero bitstring."""
        zero_bitstring = "0" * int(circuit.num_clbits)
        return {zero_bitstring: int(self.shots)}


def build_buggy_estimator(
    run_seed: int,
    *,
    parallel_processes: int,
) -> NaivePauliEstimator:
    """Build the deterministic all-zero measurement estimator for one run."""
    params = load_rq1_params()
    return AllZeroMeasurementBuggyEstimator(
        shots=params.shots,
        seed=int(run_seed),
        parallel_processes=parallel_processes,
    )
