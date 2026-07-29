# Correlation Analysis

This directory contains the main `RQ2` experiments from the paper:
perturbation scans that test whether the acceptance check (`AC`) correlates
with solution quality across different target systems.

The family is organized around one shared hardware-efficient protocol applied
to several systems. `h2/` is the reference instance for that protocol. The
other directories keep the same overall flow and change only the target
problem and its derived acceptance operators.

## Experiment Variants

- `h2/`
  - Reference perturbation scan for H2.
- `lih/`
  - LiH perturbation scan using the same workflow on a different active-space
    problem.
- `beh2/`
  - BeH2 perturbation scan using the same workflow on a larger active-space
    problem.
- `h2o/`
  - H2O perturbation scan using the same workflow on a larger molecular
    system.
- `z2lgt/`
  - Z2 lattice gauge theory perturbation scan using the same workflow with
    local gauge generators instead of molecular symmetry operators.

## Outputs

Each system directory typically contains:

- `he_perturbation_scan.ipynb`
  - The executable notebook for one target system.
- `he_perturbation_scan.json`
  - The saved artifact consumed by later reporting and comparison steps.
- `*.svg`
  - Exported figures showing AC-versus-energy relationships for that system.

These artifacts feed the paper's `RQ2` tables and figures.

## Execution Order

Typical order:

1. Start with `h2/he_perturbation_scan.ipynb` if you want the reference
   workflow.
2. Run `lih/he_perturbation_scan.ipynb`, `beh2/he_perturbation_scan.ipynb`,
   `h2o/he_perturbation_scan.ipynb`, or `z2lgt/he_perturbation_scan.ipynb`
   when you want the same protocol on another system.

Each notebook is self-contained within its target-system directory and writes
its own JSON artifact next to the notebook.
