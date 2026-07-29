# Experiment Notebooks

This directory contains the executable notebooks and derived artifacts used to
evaluate the STO Framework in the companion paper. If the repository root
README explains what the STO Framework does, this directory answers the next
question: where each paper experiment lives and how to rerun it.

Experiments are grouped by experiment family rather than by research-question
number, but the mapping to the paper is straightforward.

## Experiment Map

- `fault_detection/noiseless_HE/`
  - Main source for `RQ1`.
  - H2 hardware-efficient runs with the clean baseline and injected faults.
- `correlation_analysis/`
  - Main source for `RQ2`.
  - Perturbation scans that compare acceptance-check signals with energy error
    across H2, LiH, BeH2, H2O, and Z2 lattice gauge theory.
- `screening_analysis/`
  - Main source for `RQ3`.
  - H2 screening runs that convert the acceptance signal into a practical
    threshold rule.
- `fault_detection/insert_noise/`
  - Main source for `RQ4`.
  - Replay experiments that study STO Framework diagnostics under increasing inserted
    noise.

Each experiment directory keeps notebooks, helper modules, and JSON artifacts
close together so that reruns and paper exports read from the same locations.

## Shared Conventions

- Execute notebooks in place so the notebook output and JSON artifact stay
  synchronized.
- Unless a notebook is only for reporting or inspection, expect it to write a
  JSON artifact next to the notebook.
- Treat the JSON artifact as the stable handoff for downstream reporting and
  for paper-facing figure or table generation; do not rebuild results by
  manually re-deriving the data elsewhere.

## Running One Notebook

Representative starting points are:

- `Experiment/fault_detection/noiseless_HE/baseline/experiment.ipynb`
- `Experiment/correlation_analysis/h2/he_perturbation_scan.ipynb`
- `Experiment/screening_analysis/h2/screening_analysis_100k.ipynb`

Dependency order for the main experiment families:

- `Experiment/fault_detection/noiseless_HE/baseline/experiment.ipynb`
  before any notebook under
  `Experiment/fault_detection/noiseless_HE/random_basis_measurement/`,
  `Experiment/fault_detection/noiseless_HE/coefficient_mismatch_measurement/`,
  `Experiment/fault_detection/noiseless_HE/all_zero_measurement/`,
  `Experiment/fault_detection/noiseless_HE/measurement_shift/`,
  `Experiment/fault_detection/noiseless_HE/static_hamiltonian/`, and
  `Experiment/fault_detection/noiseless_HE/static_ansatz/`
- `Experiment/fault_detection/insert_noise/no_bug/baseline/experiment.ipynb`
  before any notebook under
  `Experiment/fault_detection/insert_noise/no_bug/0x_noise_replay/` through
  `Experiment/fault_detection/insert_noise/no_bug/10x_noise_replay/`
- replay notebooks under
  `Experiment/fault_detection/insert_noise/no_bug/*_noise_replay/`
  before `Experiment/fault_detection/insert_noise/no_bug/plot_noise_scaling.ipynb`

## Resume and Lightweight Finalization

When a notebook already has its saved JSON artifact and only reporting or
finalization cells need to be refreshed, prefer resuming from the artifact
instead of rerunning the expensive search cells from scratch.

Use this approach when:

- the expensive optimization phase has already completed
- only lightweight post-processing or notebook output refresh is needed
- rerunning the notebook from the top would waste substantial time

## Connection to the Paper

The paper reads its evaluation results from this directory tree.

- `RQ1` is based on `fault_detection/noiseless_HE/`.
- `RQ2` is based on `correlation_analysis/`.
- `RQ3` is based on `screening_analysis/`.
- `RQ4` is based on `fault_detection/insert_noise/`.

If you need the full interpretation of these artifacts, read the paper.
