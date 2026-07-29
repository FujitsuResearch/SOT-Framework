from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import BackendSamplerV2, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

from sot.estimators.naive import NaivePauliEstimator


def _sample_sequence(
    estimator: NaivePauliEstimator,
    circuit: QuantumCircuit,
    operator: SparsePauliOp,
    repeats: int = 8,
) -> list[float]:
    values: list[float] = []
    for _ in range(repeats):
        stats = estimator.expectation_sparse_pauli_list_stats(circuit, [operator])[0]
        values.append(float(np.real(stats.exp)))
    return values


def test_default_sampler_varies_but_is_reproducible() -> None:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    op = SparsePauliOp.from_list([("Z", 1.0)])

    est_1 = NaivePauliEstimator(shots=200, seed=7)
    seq_1 = _sample_sequence(est_1, circuit, op)

    est_2 = NaivePauliEstimator(shots=200, seed=7)
    seq_2 = _sample_sequence(est_2, circuit, op)

    assert len(set(seq_1)) > 1
    assert seq_1 == seq_2


def test_explicit_statevector_sampler_int_seed_is_normalized() -> None:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    op = SparsePauliOp.from_list([("Z", 1.0)])

    explicit_sampler = StatevectorSampler(default_shots=200, seed=5)
    estimator = NaivePauliEstimator(shots=200, sampler=explicit_sampler, seed=11)
    seq = _sample_sequence(estimator, circuit, op)

    assert len(set(seq)) > 1
    assert isinstance(estimator.sampler, StatevectorSampler)
    assert isinstance(estimator.sampler.seed, np.random.Generator)


def test_backend_sampler_seed_is_advanced_each_call() -> None:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    op = SparsePauliOp.from_list([("Z", 1.0)])

    backend_1 = AerSimulator(method="density_matrix", seed_simulator=123)
    sampler_1 = BackendSamplerV2(backend=backend_1)
    est_1 = NaivePauliEstimator(shots=200, sampler=sampler_1, seed=17)
    seq_1 = _sample_sequence(est_1, circuit, op)

    backend_2 = AerSimulator(method="density_matrix", seed_simulator=123)
    sampler_2 = BackendSamplerV2(backend=backend_2)
    est_2 = NaivePauliEstimator(shots=200, sampler=sampler_2, seed=17)
    seq_2 = _sample_sequence(est_2, circuit, op)

    assert len(set(seq_1)) > 1
    assert seq_1 == seq_2


def test_fresh_estimators_restart_default_sampler_sequence_from_seed() -> None:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    op = SparsePauliOp.from_list([("Z", 1.0)])

    def _build_estimator(run_seed: int) -> NaivePauliEstimator:
        return NaivePauliEstimator(shots=200, seed=run_seed)

    seq_1 = _sample_sequence(_build_estimator(23), circuit, op)
    seq_2 = _sample_sequence(_build_estimator(23), circuit, op)
    seq_3 = _sample_sequence(_build_estimator(24), circuit, op)

    assert seq_1 == seq_2
    assert seq_1 != seq_3


def test_sampler_factory_builds_fresh_samplers_for_fresh_estimators() -> None:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    op = SparsePauliOp.from_list([("Z", 1.0)])

    seen_seeds: list[int] = []

    def sampler_factory(run_seed: int) -> BackendSamplerV2:
        seen_seeds.append(int(run_seed))
        backend = AerSimulator(method="density_matrix", seed_simulator=int(run_seed))
        return BackendSamplerV2(backend=backend)

    assert seen_seeds == []

    def _build_estimator(run_seed: int) -> NaivePauliEstimator:
        return NaivePauliEstimator(
            shots=200,
            sampler_factory=sampler_factory,
            seed=run_seed,
        )

    seq_1 = _sample_sequence(_build_estimator(31), circuit, op)
    seq_2 = _sample_sequence(_build_estimator(31), circuit, op)
    seq_3 = _sample_sequence(_build_estimator(32), circuit, op)

    assert seen_seeds == [31, 31, 32]
    assert seq_1 == seq_2
    assert seq_1 != seq_3
