from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from numbers import Integral
from typing import Any, Callable, Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.primitives import BaseSamplerV2, StatevectorSampler
from qiskit.primitives.containers.bit_array import BitArray
from qiskit.quantum_info import SparsePauliOp

from ..estimator import Estimator, ExpectationStats, VarianceStats


class NaivePauliEstimator(Estimator):
    """Naive one-circuit-per-term estimator based on sampler counts."""

    def __init__(
        self,
        shots: int = 20_000,
        sampler: BaseSamplerV2 | None = None,
        sampler_factory: Callable[[int], BaseSamplerV2] | None = None,
        seed: int | None = 7,
        parallel_processes: int = 1,
        measurement_transpile_options: dict[str, Any] | None = None,
    ) -> None:
        """Create a naive shot-based estimator.

        Args:
            shots: Shot count for each measurement circuit.
            sampler: Optional sampler primitive. If omitted, StatevectorSampler
                is created internally.
            sampler_factory: Optional callable that builds a fresh sampler for a
                given run seed. Use this when the sampler carries mutable state
                or wraps a backend that should be re-created per workflow run.
            seed: Seed for estimator-side RNG.
            parallel_processes: Number of worker processes used to evaluate
                decomposed Pauli labels in parallel.
                ``1`` disables multiprocessing.
            measurement_transpile_options: Optional keyword arguments passed to
                ``qiskit.transpile`` for each measurement circuit after
                basis-change insertion.
        """
        self.shots = int(shots)
        if self.shots <= 0:
            raise ValueError("The number of shots must be positive.")
        self.parallel_processes = int(parallel_processes)
        if self.parallel_processes <= 0:
            raise ValueError("parallel_processes must be positive.")
        self.measurement_transpile_options = dict(measurement_transpile_options or {})
        if sampler is not None and sampler_factory is not None:
            raise ValueError("Specify either sampler or sampler_factory, not both.")
        self._sampler_factory = sampler_factory
        self._template_sampler = (
            self._normalize_sampler_seed(sampler) if sampler is not None else None
        )
        self._default_run_seed = 7 if seed is None else int(seed)
        self.rng = np.random.default_rng(seed)
        if sampler is None and sampler_factory is None:
            # Pass a Generator instead of an int seed so repeated ``run`` calls
            # advance RNG state and produce shot-to-shot variability.
            self.sampler = StatevectorSampler(
                default_shots=shots,
                seed=self.rng,
            )
        else:
            self.sampler = self._template_sampler

    def _normalize_sampler_seed(self, sampler: BaseSamplerV2) -> BaseSamplerV2:
        """Normalize sampler seed behavior for repeated-run variability."""
        if isinstance(sampler, StatevectorSampler) and isinstance(
            sampler.seed, Integral
        ):
            return StatevectorSampler(
                default_shots=int(sampler.default_shots),
                seed=np.random.default_rng(int(sampler.seed)),
            )
        return sampler

    def _build_sampler_for_run(self, run_seed: int) -> BaseSamplerV2:
        """Build a sampler instance for one workflow run."""
        if self._sampler_factory is not None:
            sampler = self._sampler_factory(int(run_seed))
            return self._normalize_sampler_seed(sampler)
        if isinstance(self._template_sampler, StatevectorSampler):
            return StatevectorSampler(
                default_shots=int(self._template_sampler.default_shots),
                seed=np.random.default_rng(int(run_seed)),
            )
        if self._template_sampler is not None:
            return self._template_sampler
        return StatevectorSampler(
            default_shots=self.shots,
            seed=np.random.default_rng(int(run_seed)),
        )

    def _ensure_sampler(self) -> BaseSamplerV2:
        """Return the active sampler, building one lazily when needed."""
        if self.sampler is None:
            self.sampler = self._build_sampler_for_run(self._default_run_seed)
        return self.sampler

    def _prepare_sampler_for_run(self) -> None:
        """Advance backend-level RNG seed when the sampler supports it."""
        sampler = self._ensure_sampler()
        backend = getattr(sampler, "backend", None)
        if backend is None or not hasattr(backend, "set_options"):
            return
        options = getattr(backend, "options", None)
        if options is None or not hasattr(options, "seed_simulator"):
            return
        run_seed = int(self.rng.integers(0, np.iinfo(np.int32).max))
        backend.set_options(seed_simulator=run_seed)

    def _pauli_terms(self, op: SparsePauliOp) -> list[tuple[str, complex]]:
        """Return simplified Pauli terms as ``(label, coefficient)`` pairs."""
        return sorted(op.simplify().to_list(), key=lambda item: item[0])

    def _add_basis_change(self, circuit: QuantumCircuit, label: str) -> QuantumCircuit:
        """Rotate measurement basis for a Pauli label into Z basis."""
        qc = circuit.copy()
        n_qubits = qc.num_qubits

        for qubit in range(n_qubits):
            pauli = label[-1 - qubit]
            if pauli == "X":
                qc.h(qubit)
            elif pauli == "Y":
                qc.sdg(qubit)
                qc.h(qubit)

        return qc

    def _meas_qubits_for_label(self, label: str) -> list[int]:
        """Return qubit indices requiring measurement for ``label``."""
        return [idx for idx, pauli in enumerate(reversed(label)) if pauli in "XYZ"]

    def _build_measure_circuit(
        self, base: QuantumCircuit, label: str
    ) -> QuantumCircuit | None:
        """Create one measurement circuit for a single Pauli label."""
        qubits = self._meas_qubits_for_label(label)
        if not qubits:
            return None

        basis = "".join("I" if pauli in "ZI" else pauli for pauli in label)
        qc = self._add_basis_change(base, basis)
        classical = ClassicalRegister(len(qubits), "m")
        qc.add_register(classical)
        for idx, qubit in enumerate(qubits):
            qc.measure(qubit, classical[idx])
        return self._transpile_measure_circuit(qc)

    def _resolve_measurement_transpile_options(self) -> dict[str, Any]:
        """Resolve transpile options for measurement circuits."""
        options = dict(self.measurement_transpile_options)
        options.setdefault("optimization_level", 0)
        if "basis_gates" in options:
            return options

        sampler = self._ensure_sampler()
        backend = getattr(sampler, "backend", None)
        if backend is None:
            return options

        # Prefer backend target operation names when available.
        target = getattr(backend, "target", None)
        if target is not None:
            names = getattr(target, "operation_names", None)
            if names:
                blocked = {"barrier", "measure", "reset", "delay", "store"}
                basis = [name for name in names if name not in blocked]
                if basis:
                    options["basis_gates"] = basis
                    return options

        # Fall back to backend configuration basis gates.
        if hasattr(backend, "configuration"):
            try:
                config = backend.configuration()
            except Exception:
                config = None
            if config is not None:
                basis = getattr(config, "basis_gates", None)
                if basis:
                    options["basis_gates"] = list(basis)
        return options

    def _transpile_measure_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Transpile one measurement circuit into backend-aligned basis gates."""
        options = self._resolve_measurement_transpile_options()
        try:
            return transpile(circuit, **options)
        except Exception:
            # Keep the original circuit if transpilation is unavailable.
            return circuit

    def _run_sampler_counts(self, circuit: QuantumCircuit) -> dict[str, int]:
        """Execute one sampler job and return integer counts."""
        sampler = self._ensure_sampler()
        self._prepare_sampler_for_run()
        job = sampler.run([circuit], shots=self.shots)
        result = job.result()
        joined = result[0].join_data()
        if not isinstance(joined, BitArray):
            raise TypeError(f"Expected BitArray, got {type(joined).__name__}")
        return joined.get_counts()

    def _counts_to_ev_se(self, counts: dict[str, int]) -> tuple[float, float]:
        """Convert parity counts to expectation value and standard error."""
        shots = int(sum(counts.values()))
        if shots == 0:
            raise ValueError("Counts must be non-empty.")

        total = 0.0
        for bitstring, freq in counts.items():
            parity = -1.0 if bitstring.count("1") % 2 else 1.0
            total += parity * float(freq)

        exp = total / shots
        se = float(np.sqrt(max(0.0, 1.0 - exp * exp)) / np.sqrt(shots))
        return float(exp), se

    def _measure_pauli_ev_se(
        self,
        circuit: QuantumCircuit,
        label: str,
    ) -> tuple[float, float]:
        """Estimate expectation and standard error for one Pauli label."""
        meas_circuit = self._build_measure_circuit(circuit, label)
        if meas_circuit is None:
            return 1.0, 0.0

        counts = self._run_sampler_counts(meas_circuit)
        return self._counts_to_ev_se(counts)

    def _estimate_operator_list_ev_se(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[tuple[complex, float]]:
        """Estimate multiple operators while reusing shared Pauli-term results."""
        terms_per_operator: list[list[tuple[str, complex]]] = [
            self._pauli_terms(operator) for operator in operators
        ]
        labels = self._collect_unique_labels(terms_per_operator)
        label_stats = self._measure_label_stats(circuit, labels)

        out: list[tuple[complex, float]] = []
        for terms in terms_per_operator:
            total = 0.0 + 0.0j
            variance_sum = 0.0
            for label, coeff in terms:
                exp, se = label_stats[label]
                total += coeff * exp
                variance_sum += (abs(coeff) ** 2) * (se**2)
            out.append((total, float(np.sqrt(variance_sum))))

        return out

    def _collect_unique_labels(
        self,
        terms_per_operator: Sequence[Sequence[tuple[str, complex]]],
    ) -> list[str]:
        """Collect unique Pauli labels while preserving first-seen order."""
        labels: list[str] = []
        seen: set[str] = set()
        for terms in terms_per_operator:
            for label, _ in terms:
                if label in seen:
                    continue
                seen.add(label)
                labels.append(label)
        return labels

    def _measure_label_stats(
        self,
        circuit: QuantumCircuit,
        labels: Sequence[str],
    ) -> dict[str, tuple[float, float]]:
        """Measure Pauli-label statistics with optional multiprocessing."""
        if self.parallel_processes <= 1 or len(labels) <= 1:
            return {
                label: self._measure_pauli_ev_se(circuit, label) for label in labels
            }
        return self._measure_label_stats_parallel(circuit, labels)

    def _measure_label_stats_parallel(
        self,
        circuit: QuantumCircuit,
        labels: Sequence[str],
    ) -> dict[str, tuple[float, float]]:
        """Measure Pauli labels in parallel and return a label->stats map."""
        worker_count = min(self.parallel_processes, len(labels))
        worker_base_seeds = self._make_worker_base_seeds(len(labels))
        worker_init_kwargs = self._worker_estimator_init_kwargs()
        estimator_cls = type(self)
        try:
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        estimator_cls._measure_single_label_worker,
                        estimator_cls,
                        circuit,
                        label,
                        self.shots,
                        self.sampler,
                        self._sampler_factory,
                        base_seed,
                        worker_init_kwargs,
                    )
                    for label, base_seed in zip(labels, worker_base_seeds)
                ]
                return {
                    label: (exp, se)
                    for label, exp, se in (future.result() for future in futures)
                }
        except (PermissionError, OSError, TypeError, AttributeError):
            # Some restricted environments disallow process-level primitives
            # used by multiprocessing (for example semaphore creation), and
            # some sampler instances are not process-serializable.
            return {
                label: self._measure_pauli_ev_se(circuit, label) for label in labels
            }

    def _make_worker_base_seeds(self, count: int) -> list[int]:
        """Return deterministic, distinct seeds for each parallel worker task."""
        if count <= 0:
            return []
        seed_upper_bound = int(np.iinfo(np.int32).max)
        seeds = self.rng.choice(seed_upper_bound, size=count, replace=False)
        return [int(seed) for seed in seeds]

    def _worker_estimator_init_kwargs(self) -> dict[str, Any]:
        """Return estimator-constructor kwargs forwarded to worker processes."""
        return {
            "measurement_transpile_options": dict(self.measurement_transpile_options),
        }

    @staticmethod
    def _measure_single_label_worker(
        estimator_cls: type[NaivePauliEstimator],
        circuit: QuantumCircuit,
        label: str,
        shots: int,
        sampler: BaseSamplerV2 | None,
        sampler_factory: Callable[[int], BaseSamplerV2] | None,
        base_seed: int,
        worker_init_kwargs: dict[str, Any] | None = None,
    ) -> tuple[str, float, float]:
        """Worker entry point for one Pauli-label measurement."""
        worker_seed = NaivePauliEstimator._new_worker_seed(base_seed)
        worker_sampler = NaivePauliEstimator._sampler_for_worker(
            sampler=sampler,
            sampler_factory=sampler_factory,
            shots=shots,
            seed=worker_seed,
        )
        estimator = NaivePauliEstimator._build_worker_estimator(
            estimator_cls=estimator_cls,
            shots=shots,
            sampler=worker_sampler,
            seed=worker_seed,
            worker_init_kwargs=worker_init_kwargs,
        )
        exp, se = estimator._measure_pauli_ev_se(circuit, label)
        return label, exp, se

    @staticmethod
    def _build_worker_estimator(
        estimator_cls: type[NaivePauliEstimator],
        shots: int,
        sampler: BaseSamplerV2,
        seed: int,
        worker_init_kwargs: dict[str, Any] | None = None,
    ) -> NaivePauliEstimator:
        """Build worker estimator instance with parallel disabled."""
        constructor_kwargs: dict[str, Any] = {
            "shots": shots,
            "sampler": sampler,
            "seed": seed,
        }
        if worker_init_kwargs:
            constructor_kwargs.update(worker_init_kwargs)
        try:
            return estimator_cls(
                parallel_processes=1,
                **constructor_kwargs,
            )
        except TypeError:
            try:
                return estimator_cls(**constructor_kwargs)
            except TypeError:
                return estimator_cls(
                    shots=shots,
                    sampler=sampler,
                    seed=seed,
                )

    @staticmethod
    def _new_worker_seed(base_seed: int) -> int:
        """Resolve worker seed from parent-provided base seed deterministically."""
        return int(base_seed)

    @staticmethod
    def _sampler_for_worker(
        sampler: BaseSamplerV2 | None,
        sampler_factory: Callable[[int], BaseSamplerV2] | None,
        shots: int,
        seed: int,
    ) -> BaseSamplerV2:
        """Create a worker-local sampler instance initialized with worker seed."""
        if sampler_factory is not None:
            return sampler_factory(int(seed))
        if sampler is None:
            return StatevectorSampler(
                default_shots=int(shots),
                seed=np.random.default_rng(seed),
            )
        if isinstance(sampler, StatevectorSampler):
            return StatevectorSampler(
                default_shots=int(sampler.default_shots),
                seed=np.random.default_rng(seed),
            )
        return sampler

    def expectation_sparse_pauli_list_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[ExpectationStats]:
        """Evaluate batched expectation and standard error using sampler counts."""
        raw_stats = self._estimate_operator_list_ev_se(circuit, operators)
        return [
            ExpectationStats(exp=exp, standard_error=standard_error)
            for exp, standard_error in raw_stats
        ]

    def variance_stats(
        self,
        circuit: QuantumCircuit,
        operators: Sequence[SparsePauliOp],
    ) -> list[VarianceStats]:
        """Evaluate variance diagnostics without reusing label measurements.

        ``sigma`` for ``Var(A)`` is currently derived downstream from the
        reported ``<A>`` and ``<A^2>`` standard errors under an independence
        assumption. To keep that assumption valid, this method measures
        ``A`` and ``A^2`` in separate sampler runs.
        """
        out: list[VarianceStats] = []
        for operator in operators:
            s_stats = self.expectation_sparse_pauli_list_stats(circuit, [operator])[0]
            squared_operator = (operator @ operator).simplify()
            s2_stats = self.expectation_sparse_pauli_list_stats(
                circuit,
                [squared_operator],
            )[0]
            exp_s = float(np.real_if_close(s_stats.exp))
            exp_s2 = float(np.real_if_close(s2_stats.exp))
            out.append(
                VarianceStats(
                    exp_s=exp_s,
                    se_s=s_stats.standard_error,
                    exp_s2=exp_s2,
                    se_s2=s2_stats.standard_error,
                    variance=float(exp_s2 - exp_s**2),
                )
            )
        return out
