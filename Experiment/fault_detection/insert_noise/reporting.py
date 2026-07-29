from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
from IPython.display import display

BASELINE_COLOR = "tab:blue"
BUGGY_COLOR = "tab:orange"
VQE_STEP_AXIS_LABEL = "VQE step"
OBJECTIVE_VALUE_AXIS_LABEL = "Objective value (Hartree)"


def _slugify_title(text: str) -> str:
    return (
        text.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("[", "")
        .replace("]", "")
        .replace("(", "")
        .replace(")", "")
        .replace("^", "")
        .replace(",", "")
    )


def _finalize_figure(
    *,
    output_dir: Path | None,
    filename: str,
) -> None:
    figure = plt.gcf()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_dir / filename, bbox_inches="tight")
        original_titles = [axes.get_title() for axes in figure.axes]
        for axes in figure.axes:
            axes.set_title("")
        stem = Path(filename).stem
        suffix = Path(filename).suffix or ".svg"
        figure.savefig(output_dir / f"{stem}_notitle{suffix}", bbox_inches="tight")
        for axes, title in zip(figure.axes, original_titles):
            axes.set_title(title)
    display(figure)
    plt.close(figure)


def _apply_title(title: str | None) -> None:
    if title is not None:
        plt.title(title)


def _print_hc_detail_table(
    run_payload: Mapping[str, Any],
    operator_name: str,
    *,
    show_three_sigma: bool = False,
) -> None:
    hc = run_payload["hc"][operator_name]
    hc_indices = [int(x) for x in hc["indices"]]
    hc_values = [float(x) for x in hc["values"]]
    hc_standard_errors = [float(x) for x in hc["standard_errors"]]
    hc_sigma_multiplier = float(run_payload["hc_sigma_multiplier"])
    thresholds = [hc_sigma_multiplier * sigma for sigma in hc_standard_errors]
    pass_flags = [value <= threshold for value, threshold in zip(hc_values, thresholds)]
    false_count = sum(1 for passed in pass_flags if not passed)
    if show_three_sigma:
        header = (
            f"{'step':>6} {'abs_commutator':>18} {'standard_error':>18} "
            f"{'threshold':>18} {'pass':>12}"
        )
    else:
        header = f"{'step':>6} {'abs_commutator':>18} {'standard_error':>18}"

    print(f"HC detail table ({operator_name})")
    print(f"False count ({operator_name}) = {false_count}")
    print(header)
    print("-" * len(header))
    for step_index, value, sigma, threshold, passed in zip(
        hc_indices,
        hc_values,
        hc_standard_errors,
        thresholds,
        pass_flags,
    ):
        if show_three_sigma:
            print(
                f"{step_index:6d} {value:18.9e} {sigma:18.9e} "
                f"{threshold:18.9e} {str(passed):>12}"
            )
        else:
            print(f"{step_index:6d} {value:18.9e} {sigma:18.9e}")


def _display_insert_noise_run_report(
    run_payload: Mapping[str, Any],
    *,
    title_prefix: str,
    exact_energy: float,
    show_multi_start: bool,
    output_dir: Path | None = None,
    title_overrides: Mapping[str, str] | None = None,
    show_three_sigma: bool = False,
) -> None:
    print(f"Loaded objective={float(run_payload['objective_value']):+.12f}")
    print(
        f"energy_error={float(run_payload['objective_value']) - float(exact_energy):+.6e}"
    )
    print(f"num_steps={int(run_payload['num_steps'])}")
    if show_multi_start and "multi_start" in run_payload:
        print(
            f"num_initializations={int(run_payload['multi_start']['num_initializations'])}"
        )
    print(run_payload["final_oracle_report_text"])

    indices = [int(x) for x in run_payload["indices"]]
    objective_values = [float(x) for x in run_payload["objective_values"]]
    hc_sigma_multiplier = float(run_payload["hc_sigma_multiplier"])
    resolved_title_overrides = dict(title_overrides or {})

    plt.figure(figsize=(6.8, 4.2))
    plt.plot(indices, objective_values, linewidth=1.2, marker="o", markersize=3.2)
    plt.axhline(
        float(exact_energy),
        color="black",
        linestyle="--",
        label="Exact ground energy",
    )
    plt.xlabel(VQE_STEP_AXIS_LABEL)
    plt.ylabel(OBJECTIVE_VALUE_AXIS_LABEL)
    _apply_title(
        resolved_title_overrides.get(
            "objective_convergence",
            f"{title_prefix} objective convergence",
        )
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _finalize_figure(
        output_dir=output_dir,
        filename=f"{_slugify_title(title_prefix)}_objective_convergence.svg",
    )

    for operator_name in ("N", "S^2"):
        hc = run_payload["hc"][operator_name]
        hc_indices = [int(x) for x in hc["indices"]]
        hc_values = [float(x) for x in hc["values"]]
        hc_standard_errors = [float(x) for x in hc["standard_errors"]]
        thresholds = [hc_sigma_multiplier * sigma for sigma in hc_standard_errors]

        plt.figure(figsize=(6.8, 4.2))
        plt.plot(
            hc_indices,
            hc_values,
            marker="o",
            linewidth=1.3,
            label=f"|<[H,{operator_name}]>|",
        )
        if show_three_sigma:
            plt.plot(
                hc_indices,
                thresholds,
                linestyle="--",
                color="tab:blue",
                alpha=0.75,
                label=f"{hc_sigma_multiplier:g} sigma threshold",
            )
        plt.xlabel("VQE step")
        plt.ylabel(f"|<[H,{operator_name}]>|")
        _apply_title(
            resolved_title_overrides.get(
                f"hc_trace_{operator_name}",
                f"{title_prefix} |<[H,{operator_name}]>| trace",
            )
        )
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        _finalize_figure(
            output_dir=output_dir,
            filename=f"{_slugify_title(title_prefix)}_hc_trace_{_slugify_title(operator_name)}.svg",
        )

        _print_hc_detail_table(
            run_payload,
            operator_name,
            show_three_sigma=show_three_sigma,
        )

    if not show_multi_start or "multi_start" not in run_payload:
        return

    trial_objectives = [
        float(item["objective_value"]) for item in run_payload["multi_start"]["trials"]
    ]
    trial_ids = [int(item["run_id"]) for item in run_payload["multi_start"]["trials"]]

    plt.figure(figsize=(6.8, 4.2))
    plt.scatter(trial_ids, trial_objectives, s=28, alpha=0.8)
    plt.axhline(
        float(exact_energy),
        color="tab:red",
        linestyle="--",
        label="Exact ground energy",
    )
    plt.xlabel("Trial index")
    plt.ylabel("Final objective value")
    _apply_title(
        resolved_title_overrides.get(
            "multi_start_trial_objectives",
            f"{title_prefix} multi-start trial objectives",
        )
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _finalize_figure(
        output_dir=output_dir,
        filename=f"{_slugify_title(title_prefix)}_multi_start_trial_objectives.svg",
    )


def display_insert_noise_baseline_report(
    run_payload: Mapping[str, Any],
    *,
    title_prefix: str,
    exact_energy: float,
    output_dir: Path | None = None,
    title_overrides: Mapping[str, str] | None = None,
    show_three_sigma: bool = False,
) -> None:
    _display_insert_noise_run_report(
        run_payload,
        title_prefix=title_prefix,
        exact_energy=exact_energy,
        show_multi_start=True,
        output_dir=output_dir,
        title_overrides=title_overrides,
        show_three_sigma=show_three_sigma,
    )


def display_insert_noise_replay_report(
    run_payload: Mapping[str, Any],
    *,
    title_prefix: str,
    exact_energy: float,
    output_dir: Path | None = None,
    title_overrides: Mapping[str, str] | None = None,
    show_three_sigma: bool = False,
) -> None:
    _display_insert_noise_run_report(
        run_payload,
        title_prefix=title_prefix,
        exact_energy=exact_energy,
        show_multi_start=False,
        output_dir=output_dir,
        title_overrides=title_overrides,
        show_three_sigma=show_three_sigma,
    )


def display_insert_noise_static_hamiltonian_baseline_report(
    run_payload: Mapping[str, Any],
    *,
    title_prefix: str,
    output_dir: Path | None = None,
    title_overrides: Mapping[str, str] | None = None,
    show_three_sigma: bool = False,
) -> None:
    print(f"exact_energy_clean={float(run_payload['exact_energy_clean']):+.12f}")
    print(f"exact_energy_buggy={float(run_payload['exact_energy_buggy']):+.12f}")
    print(f"bug_terms={run_payload['bug_terms']}")
    display_insert_noise_baseline_report(
        run_payload,
        title_prefix=title_prefix,
        exact_energy=float(run_payload["exact_energy_clean"]),
        output_dir=output_dir,
        title_overrides=title_overrides,
        show_three_sigma=show_three_sigma,
    )


def display_insert_noise_static_hamiltonian_comparison(
    *,
    baseline_payload: Mapping[str, Any],
    buggy_payload: Mapping[str, Any],
    title_prefix: str,
    output_dir: Path | None = None,
    title_overrides: Mapping[str, str] | None = None,
    show_three_sigma: bool = False,
) -> None:
    exact_energy_clean = float(buggy_payload["exact_energy_clean"])
    hc_sigma_multiplier = float(buggy_payload["hc_sigma_multiplier"])
    baseline_noise_model = baseline_payload.get("noise_model")
    if isinstance(baseline_noise_model, Mapping):
        scale_label = str(baseline_noise_model.get("name", "unknown"))
    else:
        scale_label = "baseline"

    print(f"same_scale={scale_label}")
    print(f"bug_terms={buggy_payload['bug_terms']}")
    print(f"Loaded baseline objective={float(baseline_payload['objective_value']):+.12f}")
    print(f"Loaded buggy objective={float(buggy_payload['objective_value']):+.12f}")
    print(
        "delta_objective="
        f"{float(buggy_payload['objective_value']) - float(baseline_payload['objective_value']):+.6e}"
    )

    baseline_indices = [int(x) for x in baseline_payload["indices"]]
    baseline_objective_values = [float(x) for x in baseline_payload["objective_values"]]
    buggy_indices = [int(x) for x in buggy_payload["indices"]]
    buggy_objective_values = [float(x) for x in buggy_payload["objective_values"]]
    resolved_title_overrides = dict(title_overrides or {})

    plt.figure(figsize=(6.8, 4.2))
    plt.plot(
        baseline_indices,
        baseline_objective_values,
        linewidth=1.2,
        linestyle="-",
        marker="o",
        markersize=3.0,
        color=BASELINE_COLOR,
        label="Clean",
    )
    plt.plot(
        buggy_indices,
        buggy_objective_values,
        linewidth=1.2,
        linestyle="-",
        marker="s",
        markersize=3.0,
        color=BUGGY_COLOR,
        label="Buggy",
    )
    plt.axhline(
        exact_energy_clean,
        color="black",
        linestyle="--",
        label="Exact clean energy",
    )
    plt.xlabel(VQE_STEP_AXIS_LABEL)
    plt.ylabel(OBJECTIVE_VALUE_AXIS_LABEL)
    _apply_title(
        resolved_title_overrides.get(
            "objective_convergence",
            f"{title_prefix} objective convergence",
        )
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _finalize_figure(
        output_dir=output_dir,
        filename=f"{_slugify_title(title_prefix)}_objective_convergence.svg",
    )

    print("\nClean oracle report:")
    print(baseline_payload["final_oracle_report_text"])
    print("\nBuggy oracle report:")
    print(buggy_payload["final_oracle_report_text"])

    for operator_name in ("N", "S^2"):
        baseline_hc = baseline_payload["hc"][operator_name]
        buggy_hc = buggy_payload["hc"][operator_name]

        baseline_indices = [int(x) for x in baseline_hc["indices"]]
        baseline_values = [float(x) for x in baseline_hc["values"]]
        baseline_standard_errors = [float(x) for x in baseline_hc["standard_errors"]]
        baseline_thresholds = [
            hc_sigma_multiplier * sigma for sigma in baseline_standard_errors
        ]

        buggy_indices = [int(x) for x in buggy_hc["indices"]]
        buggy_values = [float(x) for x in buggy_hc["values"]]
        buggy_standard_errors = [float(x) for x in buggy_hc["standard_errors"]]
        buggy_thresholds = [hc_sigma_multiplier * sigma for sigma in buggy_standard_errors]

        plt.figure(figsize=(6.8, 4.2))
        baseline_line, = plt.plot(
            baseline_indices,
            baseline_values,
            marker="o",
            linewidth=1.2,
            linestyle="-",
            color=BASELINE_COLOR,
            label=f"Clean |<[H,{operator_name}]>|",
        )
        if show_three_sigma:
            plt.plot(
                baseline_indices,
                baseline_thresholds,
                linestyle=":",
                color=baseline_line.get_color(),
                alpha=0.75,
                label=f"Clean {hc_sigma_multiplier:g} sigma threshold",
            )
        buggy_line, = plt.plot(
            buggy_indices,
            buggy_values,
            marker="s",
            linewidth=1.2,
            linestyle="-",
            color=BUGGY_COLOR,
            label=f"Buggy |<[H,{operator_name}]>|",
        )
        if show_three_sigma:
            plt.plot(
                buggy_indices,
                buggy_thresholds,
                linestyle="-.",
                color=buggy_line.get_color(),
                alpha=0.75,
                label=f"Buggy {hc_sigma_multiplier:g} sigma threshold",
            )
        plt.xlabel("VQE step")
        plt.ylabel(f"|<[H,{operator_name}]>|")
        _apply_title(
            resolved_title_overrides.get(
                f"hc_trace_{operator_name}",
                f"{title_prefix} |<[H,{operator_name}]>| trace",
            )
        )
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        _finalize_figure(
            output_dir=output_dir,
            filename=f"{_slugify_title(title_prefix)}_hc_trace_{_slugify_title(operator_name)}.svg",
        )

        print(f"\nClean HC details ({operator_name})")
        _print_hc_detail_table(
            {
                "hc": {operator_name: baseline_hc},
                "hc_sigma_multiplier": hc_sigma_multiplier,
            },
            operator_name,
            show_three_sigma=show_three_sigma,
        )
        print(f"\nBuggy HC details ({operator_name})")
        _print_hc_detail_table(
            {
                "hc": {operator_name: buggy_hc},
                "hc_sigma_multiplier": hc_sigma_multiplier,
            },
            operator_name,
            show_three_sigma=show_three_sigma,
        )

    baseline_trial_objectives = [
        float(item["objective_value"]) for item in baseline_payload["multi_start"]["trials"]
    ]
    baseline_trial_ids = [
        int(item["run_id"]) for item in baseline_payload["multi_start"]["trials"]
    ]
    buggy_trial_objectives = [
        float(item["objective_value"]) for item in buggy_payload["multi_start"]["trials"]
    ]
    buggy_trial_ids = [
        int(item["run_id"]) for item in buggy_payload["multi_start"]["trials"]
    ]

    plt.figure(figsize=(6.8, 4.2))
    plt.scatter(
        baseline_trial_ids,
        baseline_trial_objectives,
        s=28,
        alpha=0.8,
        color=BASELINE_COLOR,
        zorder=3,
        label="Clean trials",
    )
    plt.scatter(
        buggy_trial_ids,
        buggy_trial_objectives,
        s=28,
        alpha=0.8,
        marker="s",
        color=BUGGY_COLOR,
        zorder=2,
        label="Buggy",
    )
    plt.axhline(
        exact_energy_clean,
        color="black",
        linestyle="--",
        label="Exact clean energy",
    )
    plt.xlabel("Trial index")
    plt.ylabel("Final objective value")
    _apply_title(
        resolved_title_overrides.get(
            "multi_start_trial_objectives",
            f"{title_prefix} multi-start trial objectives",
        )
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _finalize_figure(
        output_dir=output_dir,
        filename=f"{_slugify_title(title_prefix)}_multi_start_trial_objectives.svg",
    )
