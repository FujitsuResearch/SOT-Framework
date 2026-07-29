from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.primitives import BackendSamplerV2, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from sot.estimators.naive import NaivePauliEstimator


def _pid_worker(_value: int) -> int:
    return os.getpid()


def _process_pool_supported() -> bool:
    try:
        with ProcessPoolExecutor(max_workers=2) as executor:
            list(executor.map(_pid_worker, [0, 1]))
        return True
    except (PermissionError, OSError):
        return False


class _RecordingNaiveEstimator(NaivePauliEstimator):
    @staticmethod
    def _measure_single_label_worker(
        estimator_cls: type[NaivePauliEstimator],
        circuit: QuantumCircuit,
        label: str,
        shots: int,
        sampler,
        sampler_factory,
        base_seed: int,
        worker_init_kwargs=None,
    ) -> tuple[str, float, float]:
        worker_seed = NaivePauliEstimator._new_worker_seed(base_seed)
        log_path = os.environ.get("SOT_TEST_PARALLEL_LOG")
        if log_path:
            line = f"{os.getpid()},{worker_seed},{label}\n".encode("utf-8")
            fd = os.open(log_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        return NaivePauliEstimator._measure_single_label_worker(
            estimator_cls,
            circuit,
            label,
            shots,
            sampler,
            sampler_factory,
            base_seed,
            worker_init_kwargs,
        )


def _parallel_case() -> tuple[QuantumCircuit, list[SparsePauliOp]]:
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.ry(0.31, 0)

    operators = [
        SparsePauliOp.from_list([("ZZ", 0.7), ("XX", -0.1), ("XY", 0.2)]),
        SparsePauliOp.from_list([("ZI", 0.5), ("IY", 0.2), ("YX", -0.15)]),
        SparsePauliOp.from_list([("YY", -0.4), ("IX", 0.3), ("ZX", 0.1)]),
    ]
    return circuit, operators


def _parallel_factory_case() -> tuple[QuantumCircuit, list[SparsePauliOp]]:
    circuit = QuantumCircuit(2)
    circuit.ry(0.7, 0)
    circuit.cx(0, 1)
    operators = [
        SparsePauliOp.from_list([("ZZ", 1.0)]),
        SparsePauliOp.from_list([("XX", 1.0)]),
    ]
    return circuit, operators


def _clean_backend_sampler_factory(run_seed: int) -> BackendSamplerV2:
    backend = AerSimulator(method="density_matrix", seed_simulator=int(run_seed))
    return BackendSamplerV2(backend=backend)


def _noisy_backend_sampler_factory(run_seed: int) -> BackendSamplerV2:
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.08, 1),
        ["rz", "sx"],
    )
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.2, 2),
        ["cx"],
    )
    backend = AerSimulator(
        method="density_matrix",
        seed_simulator=int(run_seed),
        noise_model=noise_model,
    )
    return BackendSamplerV2(backend=backend)


def test_parallel_mode_reproducible_for_fixed_seed() -> None:
    circuit, operators = _parallel_case()

    first = NaivePauliEstimator(shots=800, seed=23, parallel_processes=4)
    first_stats = first.expectation_sparse_pauli_list_stats(circuit, operators)

    second = NaivePauliEstimator(shots=800, seed=23, parallel_processes=4)
    second_stats = second.expectation_sparse_pauli_list_stats(circuit, operators)

    assert len(first_stats) == len(second_stats) == len(operators)
    for lhs, rhs in zip(first_stats, second_stats):
        assert float(np.real(lhs.exp)) == pytest.approx(float(np.real(rhs.exp)))
        assert float(np.imag(lhs.exp)) == pytest.approx(float(np.imag(rhs.exp)))
        assert lhs.standard_error == pytest.approx(rhs.standard_error)


def test_parallel_mode_reproducible_for_fixed_seed_across_repeated_runs() -> None:
    if not _process_pool_supported():
        pytest.skip("ProcessPoolExecutor is not available in this environment.")

    circuit, operators = _parallel_case()

    baseline = [
        (
            complex(stat.exp),
            float(stat.standard_error),
        )
        for stat in NaivePauliEstimator(
            shots=800,
            seed=23,
            parallel_processes=4,
        ).expectation_sparse_pauli_list_stats(circuit, operators)
    ]

    for _ in range(6):
        current = [
            (
                complex(stat.exp),
                float(stat.standard_error),
            )
            for stat in NaivePauliEstimator(
                shots=800,
                seed=23,
                parallel_processes=4,
            ).expectation_sparse_pauli_list_stats(circuit, operators)
        ]
        assert current == baseline


def test_parallel_mode_uses_multiple_processes_and_distinct_worker_seeds(
    tmp_path,
    monkeypatch,
) -> None:
    if not _process_pool_supported():
        pytest.skip("ProcessPoolExecutor is not available in this environment.")

    circuit, operators = _parallel_case()
    log_path = tmp_path / "parallel_workers.log"
    monkeypatch.setenv("SOT_TEST_PARALLEL_LOG", str(log_path))

    estimator = _RecordingNaiveEstimator(shots=400, seed=31, parallel_processes=4)
    stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
    assert len(stats) == len(operators)

    terms = [estimator._pauli_terms(operator) for operator in operators]
    labels = estimator._collect_unique_labels(terms)
    rows = [
        item
        for item in log_path.read_text(encoding="utf-8").splitlines()
        if item.strip()
    ]
    assert len(rows) == len(labels)

    pids: set[int] = set()
    seeds: list[int] = []
    for row in rows:
        pid_text, seed_text, _label = row.split(",", 2)
        pids.add(int(pid_text))
        seeds.append(int(seed_text))

    assert len(pids) >= 2
    assert len(set(seeds)) == len(seeds)


def test_parallel_mode_accepts_backend_sampler() -> None:
    sampler = BackendSamplerV2(backend=AerSimulator(method="density_matrix"))
    estimator = NaivePauliEstimator(
        shots=300,
        sampler=sampler,
        seed=11,
        parallel_processes=2,
    )

    circuit = QuantumCircuit(2)
    circuit.ry(0.4, 0)
    circuit.cx(0, 1)
    operators = [
        SparsePauliOp.from_list([("ZZ", 1.0)]),
        SparsePauliOp.from_list([("XX", 1.0)]),
    ]

    stats = estimator.expectation_sparse_pauli_list_stats(circuit, operators)
    assert len(stats) == 2
    for stat in stats:
        assert np.isfinite(float(np.real(stat.exp)))
        assert np.isfinite(stat.standard_error)


def test_parallel_mode_uses_sampler_factory_inside_worker_processes() -> None:
    if not _process_pool_supported():
        pytest.skip("ProcessPoolExecutor is not available in this environment.")

    circuit, operators = _parallel_factory_case()

    clean_estimator = NaivePauliEstimator(
        shots=600,
        sampler_factory=_clean_backend_sampler_factory,
        seed=19,
        parallel_processes=2,
    )
    noisy_estimator = NaivePauliEstimator(
        shots=600,
        sampler_factory=_noisy_backend_sampler_factory,
        seed=19,
        parallel_processes=2,
    )

    clean_stats = clean_estimator.expectation_sparse_pauli_list_stats(circuit, operators)
    noisy_stats = noisy_estimator.expectation_sparse_pauli_list_stats(circuit, operators)

    clean_values = [float(np.real(stat.exp)) for stat in clean_stats]
    noisy_values = [float(np.real(stat.exp)) for stat in noisy_stats]

    assert clean_values[0] > noisy_values[0] + 0.05
    assert clean_values[1] > noisy_values[1] + 0.05


def test_worker_estimator_receives_measurement_transpile_options() -> None:
    sampler = StatevectorSampler(default_shots=32, seed=13)
    options = {"basis_gates": ["rz", "sx", "x", "cx"], "optimization_level": 0}

    worker_estimator = NaivePauliEstimator._build_worker_estimator(
        estimator_cls=NaivePauliEstimator,
        shots=32,
        sampler=sampler,
        seed=5,
        worker_init_kwargs={"measurement_transpile_options": options},
    )

    assert worker_estimator.measurement_transpile_options == options


def test_worker_base_seeds_are_reproducible_and_not_sequential() -> None:
    first = NaivePauliEstimator(shots=32, seed=41, parallel_processes=4)
    second = NaivePauliEstimator(shots=32, seed=41, parallel_processes=4)

    first_seeds = first._make_worker_base_seeds(4)
    second_seeds = second._make_worker_base_seeds(4)

    assert first_seeds == second_seeds
    assert len(set(first_seeds)) == 4
    assert any(
        current - previous != 1
        for previous, current in zip(first_seeds, first_seeds[1:])
    )
