# Insert-Noise Fault Detection

This directory contains the main `RQ4` experiments from the paper: replay runs
that study how STO Framework diagnostics behave as inserted simulator noise becomes
stronger.

The experiment is organized around one saved H2 baseline trajectory and replay
variants that reevaluate that same trajectory under explicit noise profiles.
The checked-in variant in this tree is `no_bug/`, which keeps the Hamiltonian
unchanged and varies only the inserted noise level.

## Shared Files

- `common.py`
  - Shared replay execution logic, payload construction, noise profile
    definitions, and path helpers.
- `reporting.py`
  - Plotting and reporting helpers for replay results.

## Experiment Variants

- `no_bug/`
  - Clean-objective replay series that keeps the Hamiltonian unchanged and
    varies only the inserted noise level.
  - Includes one saved baseline, replay notebooks for `0x` through `10x`
    noise, and a comparison notebook for the noise-scaling plots.

## Outputs

The `no_bug/` directory contains:

- `baseline/`
  - The noiseless reference-run selection used for later replay.
- `0x_noise_replay/` through `10x_noise_replay/`
  - Replays of the selected baseline under progressively stronger inserted
    noise profiles.
- `plot_noise_scaling.ipynb`
  - The comparison notebook that aggregates per-scale replay artifacts into the
    paper-facing `RQ4` plots.

Each replay directory typically contains:

- `experiment.ipynb`
  - The executable replay notebook for one noise scale.
- `experiment.json`
  - The saved replay artifact consumed by later comparison steps.
- `*.svg`
  - Exported objective and HC trace figures for that replay scale.

These artifacts show how objective values, health-check signals, and
acceptance behavior degrade under controlled noise, and they feed the paper's
`RQ4` figures and noisy-run discussion.

## Execution Order

Run order:

1. Run `no_bug/baseline/experiment.ipynb` first.
2. Run one or more replay notebooks after the baseline artifact is available:
   `no_bug/0x_noise_replay/experiment.ipynb` through
   `no_bug/10x_noise_replay/experiment.ipynb`.
3. After the replay artifacts are up to date, run
   `no_bug/plot_noise_scaling.ipynb` to refresh the aggregate comparison
   figures.
