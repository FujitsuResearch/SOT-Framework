# Screening Analysis

This directory contains the `RQ3` experiment from the paper: an H2 screening run
that tests whether the acceptance-check signal can serve as a practical rule for
rejecting poor converged VQA outcomes.

It reuses the correlation-analysis machinery to turn converged-run artifacts
into practical screening thresholds and diagnostic plots. The checked-in target
in this tree is `h2/`.

## Shared Files

- `common.py`
  - Thin layer that reuses shared logic from
    `Experiment/correlation_analysis/`.
- `reporting.py`
  - Plotting and reporting helpers for screening outputs.

## Experiment Variants

- `h2/`
  - Reference screening run for H2.

## Outputs

The `h2/` directory contains:

- `screening_analysis_100k.ipynb`
  - The executable screening notebook.
- `screening_analysis_100k.json`
  - The saved artifact consumed by later reporting and export steps.
- `*.svg`
  - Exported figures for acceptance-threshold screening, recall/FPR tradeoffs,
    and diagnostic scatter or surface plots.

The screening notebook collects many converged runs, summarizes the acceptance
signal against energy quality thresholds, and writes artifacts suitable for
downstream heatmap generation and paper export.

These artifacts feed local inspection in this repository and the paper's `RQ3`
screening figure generation.

## Execution Order

The notebook is self-contained within the `h2/` directory and writes its JSON
artifact next to the notebook.
