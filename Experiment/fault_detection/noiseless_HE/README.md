# Noiseless HE Fault Detection

This directory contains the main `RQ1` experiments from the paper: H2
hardware-efficient runs used to test whether the STO Framework can detect
faulty or implausible behavior without using the exact solution as a test
oracle.

The family is organized around one clean reference run and six one-fault-at-a-
time variants. The clean reference lives in `baseline/`. Each fault variant
starts from that same H2 setting and changes just one part of the workflow,
such as the measurement basis handling, the Hamiltonian, or the ansatz.

## Experiment Variants

- `baseline/`
  - Clean reference run for the intended Hamiltonian.
- `random_basis_measurement/`
  - Replaces each non-identity Pauli measurement basis with a random X, Y, or Z
    basis choice.
- `coefficient_mismatch_measurement/`
  - Ignores Hamiltonian coefficients during measurement aggregation.
- `all_zero_measurement/`
  - Simulates a stuck-at-zero readout path.
- `measurement_shift/`
  - Applies a cyclic shift to the measured Pauli factors.
- `static_hamiltonian/`
  - Optimizes against the wrong Hamiltonian.
- `static_ansatz/`
  - Uses an underexpressive ansatz.

## Outputs

Each experiment directory typically contains:

- `experiment.ipynb`
  - The executable notebook for one scenario.
- `experiment.json`
  - The saved artifact consumed by later reporting and comparison steps.
- `*.svg`
  - Exported figures such as objective convergence, HC evolution, and summary
    plots.

These artifacts feed the paper's `RQ1` reporting flow.

## Execution Order

Run order:

1. Run `baseline/experiment.ipynb` first.
2. After the baseline JSON artifact is available, run any fault notebook you
   need:
   `random_basis_measurement/experiment.ipynb`,
   `coefficient_mismatch_measurement/experiment.ipynb`,
   `all_zero_measurement/experiment.ipynb`,
   `measurement_shift/experiment.ipynb`,
   `static_hamiltonian/experiment.ipynb`, or
   `static_ansatz/experiment.ipynb`.

If the baseline artifact is missing or stale, rerun
`baseline/experiment.ipynb` before rerunning the fault variants.
