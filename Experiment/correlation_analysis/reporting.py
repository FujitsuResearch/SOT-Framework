from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

ABS_DELTA_E_LABEL = "|ΔE|"
ABS_DELTA_E_AXIS_LABEL = "|ΔE| (Hartree)"
CORRELATION_AXIS_LABEL_FONTSIZE = 17
CORRELATION_AXIS_TICK_FONTSIZE = 16
SCREENING_TITLE_FONTSIZE = 18
SCREENING_AXIS_LABEL_FONTSIZE = 16
SCREENING_AXIS_TICK_FONTSIZE = 14
SCREENING_COLORBAR_LABEL_FONTSIZE = 14
SCREENING_COLORBAR_TICK_FONTSIZE = 14
SCREENING_ANNOTATION_FONTSIZE = 14


def _slugify_title(text: str) -> str:
    return (
        text.strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("^", "")
        .replace("|", "")
        .replace(":", "")
        .replace(",", "")
        .replace("-", "_")
    )


def _safe_corrcoef(x_values: np.ndarray, y_values: np.ndarray) -> float:
    if len(x_values) < 2 or len(y_values) < 2:
        return float("nan")
    return float(np.corrcoef(x_values, y_values)[0, 1])


def _apply_title(axis: plt.Axes, title: str, *, fontsize: float | None = None) -> None:
    if fontsize is None:
        axis.set_title(title)
        return
    axis.set_title(title, fontsize=fontsize)


def _apply_correlation_axis_style(
    axis: plt.Axes,
    *,
    xlabel: str,
    ylabel: str,
) -> None:
    axis.set_xlabel(xlabel, fontsize=CORRELATION_AXIS_LABEL_FONTSIZE)
    axis.set_ylabel(ylabel, fontsize=CORRELATION_AXIS_LABEL_FONTSIZE)
    axis.tick_params(axis="both", labelsize=CORRELATION_AXIS_TICK_FONTSIZE)


def _apply_screening_axis_style(
    axis: plt.Axes,
    *,
    xlabel: str,
    ylabel: str,
) -> None:
    axis.set_xlabel(xlabel, fontsize=SCREENING_AXIS_LABEL_FONTSIZE)
    axis.set_ylabel(ylabel, fontsize=SCREENING_AXIS_LABEL_FONTSIZE)
    axis.tick_params(axis="both", labelsize=SCREENING_AXIS_TICK_FONTSIZE)


def _finalize_figure(
    *,
    figure: plt.Figure,
    output_dir: Path | None,
    filename: str,
) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_dir / filename, bbox_inches="tight")

        stored_titles = [axis.get_title() for axis in figure.axes]
        for axis in figure.axes:
            axis.set_title("")

        stem = Path(filename).stem
        suffix = Path(filename).suffix
        figure.savefig(output_dir / f"{stem}_notitle{suffix}", bbox_inches="tight")

        for axis, title in zip(figure.axes, stored_titles):
            axis.set_title(title)

    plt.show()
    plt.close(figure)


def _build_chemistry_series(
    payload: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    perturb_results = list(payload["perturbations"])
    best_result = payload.get("best") or payload["best_start"]

    abs_delta_e = np.asarray(
        [float(item["abs_delta_e"]) for item in perturb_results],
        dtype=float,
    )
    ac_n_abs = np.asarray(
        [_chemistry_abs_variance(item, "N") for item in perturb_results],
        dtype=float,
    )
    ac_s2_abs = np.asarray(
        [_chemistry_abs_variance(item, "S^2") for item in perturb_results],
        dtype=float,
    )

    baseline_abs_delta_e = abs(
        float(best_result["objective_value"]) - float(payload["exact_energy"])
    )
    baseline_ac_n_abs = _chemistry_abs_variance(best_result, "N")
    baseline_ac_s2_abs = _chemistry_abs_variance(best_result, "S^2")

    plot_abs_delta_e = np.concatenate(
        [abs_delta_e, np.asarray([baseline_abs_delta_e], dtype=float)]
    )
    plot_ac_n_abs = np.concatenate(
        [ac_n_abs, np.asarray([baseline_ac_n_abs], dtype=float)]
    )
    plot_ac_s2_abs = np.concatenate(
        [ac_s2_abs, np.asarray([baseline_ac_s2_abs], dtype=float)]
    )
    return (
        plot_abs_delta_e,
        plot_ac_n_abs,
        plot_ac_s2_abs,
        np.maximum(
            plot_ac_n_abs,
            plot_ac_s2_abs,
        ),
    )


def _chemistry_abs_variance(item: dict[str, Any], name: str) -> float:
    named_abs_variances = item.get("named_abs_variances")
    if isinstance(named_abs_variances, dict) and name in named_abs_variances:
        return float(named_abs_variances[name])
    if name == "N":
        return float(item["ac_n_abs"])
    if name == "S^2":
        return float(item["ac_s2_abs"])
    raise KeyError(name)


def display_chemistry_perturbation_scan_report(
    payload: dict[str, Any],
    *,
    output_dir: Path | None = None,
    title_prefix: str,
    file_stem: str,
) -> None:
    perturb_results = list(payload["perturbations"])
    abs_delta_e = np.asarray(
        [float(item["abs_delta_e"]) for item in perturb_results],
        dtype=float,
    )
    ac_n_abs = np.asarray(
        [_chemistry_abs_variance(item, "N") for item in perturb_results],
        dtype=float,
    )
    ac_s2_abs = np.asarray(
        [_chemistry_abs_variance(item, "S^2") for item in perturb_results],
        dtype=float,
    )
    plot_abs_delta_e, plot_ac_n_abs, plot_ac_s2_abs, plot_max_ac_abs = (
        _build_chemistry_series(payload)
    )

    corr_n = _safe_corrcoef(abs_delta_e, ac_n_abs)
    corr_s2 = _safe_corrcoef(abs_delta_e, ac_s2_abs)
    corr_max = _safe_corrcoef(abs_delta_e, np.maximum(ac_n_abs, ac_s2_abs))

    print(f"Loaded {len(perturb_results)} perturbations")
    print(f"corr({ABS_DELTA_E_LABEL}, |Var(N)|) = {corr_n:+.6f}")
    print(f"corr({ABS_DELTA_E_LABEL}, |Var(S^2)|) = {corr_s2:+.6f}")
    print(f"corr({ABS_DELTA_E_LABEL}, max AC) = {corr_max:+.6f}")

    figure_specs = [
        (
            plot_ac_n_abs,
            "|Var(N)|",
            f"{title_prefix}: {ABS_DELTA_E_LABEL} vs |Var(N)|",
            f"{_slugify_title(file_stem)}_deltae_vs_var_n.svg",
        ),
        (
            plot_ac_s2_abs,
            "|Var(S^2)|",
            f"{title_prefix}: {ABS_DELTA_E_LABEL} vs |Var(S^2)|",
            f"{_slugify_title(file_stem)}_deltae_vs_var_s2.svg",
        ),
        (
            plot_max_ac_abs,
            "max(|Var(N)|, |Var(S^2)|)",
            f"{title_prefix}: {ABS_DELTA_E_LABEL} vs max AC",
            f"{_slugify_title(file_stem)}_deltae_vs_max_ac.svg",
        ),
    ]

    for y_values, ylabel, title, filename in figure_specs:
        figure, axis = plt.subplots(figsize=(6.8, 4.2))
        axis.scatter(plot_abs_delta_e, y_values, s=16, alpha=0.75)
        _apply_correlation_axis_style(
            axis,
            xlabel=ABS_DELTA_E_AXIS_LABEL,
            ylabel=ylabel,
        )
        _apply_title(axis, title)
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        _finalize_figure(
            figure=figure,
            output_dir=output_dir,
            filename=filename,
        )


def _compute_screening_metrics(
    abs_delta_e: np.ndarray,
    ac_values: np.ndarray,
    *,
    delta_e_thresholds: np.ndarray,
    ac_thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    recall = np.full((len(delta_e_thresholds), len(ac_thresholds)), np.nan, dtype=float)
    false_positive_rate = np.full(
        (len(delta_e_thresholds), len(ac_thresholds)),
        np.nan,
        dtype=float,
    )

    for i, tau_e in enumerate(delta_e_thresholds):
        bad_mask = abs_delta_e > tau_e
        good_mask = ~bad_mask
        num_bad = int(np.count_nonzero(bad_mask))
        num_good = int(np.count_nonzero(good_mask))

        for j, tau_ac in enumerate(ac_thresholds):
            reject_mask = ac_values > tau_ac
            if num_bad > 0:
                recall[i, j] = float(np.count_nonzero(reject_mask & bad_mask) / num_bad)
            if num_good > 0:
                false_positive_rate[i, j] = float(
                    np.count_nonzero(reject_mask & good_mask) / num_good
                )

    return recall, false_positive_rate


def _plot_screening_heatmap(
    matrix: np.ndarray,
    title: str,
    cmap_name: str,
    *,
    delta_e_thresholds: np.ndarray,
    ac_thresholds: np.ndarray,
    output_dir: Path | None,
    filename: str,
    figsize: tuple[float, float] = (6.8, 5.2),
) -> None:
    figure, axis = plt.subplots(
        figsize=figsize,
        constrained_layout=True,
    )
    image = axis.imshow(
        matrix.T,
        origin="lower",
        aspect="auto",
        cmap=cmap_name,
        vmin=0.0,
        vmax=1.0,
    )
    _apply_screening_axis_style(
        axis,
        xlabel="τ_E (Hartree)",
        ylabel="τ_AC",
    )
    _apply_title(axis, title, fontsize=SCREENING_TITLE_FONTSIZE)
    axis.set_xticks(
        np.arange(len(delta_e_thresholds)),
        [f"{value:.2e}" for value in delta_e_thresholds],
        rotation=45,
    )
    axis.set_yticks(
        np.arange(len(ac_thresholds)),
        [f"{value:.1e}" for value in ac_thresholds],
    )
    axis.tick_params(axis="both", labelsize=14)

    for row in range(matrix.shape[1]):
        for col in range(matrix.shape[0]):
            value = matrix[col, row]
            if np.isfinite(value):
                text_color = (
                    "black"
                    if (value >= 0.6 if cmap_name == "magma" else value <= 0.4)
                    else "white"
                )
                axis.text(
                    col,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=SCREENING_ANNOTATION_FONTSIZE,
                )

    color_bar = figure.colorbar(image, ax=axis)
    color_bar.ax.tick_params(labelsize=SCREENING_COLORBAR_TICK_FONTSIZE)

    _finalize_figure(
        figure=figure,
        output_dir=output_dir,
        filename=filename,
    )


def display_screening_analysis_report(
    payload: dict[str, Any],
    *,
    delta_e_thresholds: Sequence[float],
    ac_thresholds: Sequence[float],
    output_dir: Path | None = None,
    title_prefix: str,
    file_stem: str,
) -> None:
    runs = list(payload["runs"])
    abs_delta_e = np.asarray(
        [float(item["abs_delta_e"]) for item in runs],
        dtype=float,
    )
    ac_n_abs = np.asarray(
        [float(item["ac_n_abs"]) for item in runs],
        dtype=float,
    )
    ac_s2_abs = np.asarray(
        [float(item["ac_s2_abs"]) for item in runs],
        dtype=float,
    )
    ac_max_abs = np.maximum(ac_n_abs, ac_s2_abs)
    delta_e_thresholds_array = np.asarray(delta_e_thresholds, dtype=float)
    ac_thresholds_array = np.asarray(ac_thresholds, dtype=float)
    slug = _slugify_title(file_stem)

    print(f"Loaded {len(runs)} runs")
    print(f"bad-run thresholds tau_E ({ABS_DELTA_E_LABEL}):", delta_e_thresholds_array)
    print("AC screening thresholds tau_AC:", ac_thresholds_array)
    print(
        f"corr({ABS_DELTA_E_LABEL}, |Var(N)|) = {_safe_corrcoef(abs_delta_e, ac_n_abs):+.6f}"
    )
    print(
        f"corr({ABS_DELTA_E_LABEL}, |Var(S^2)|) = {_safe_corrcoef(abs_delta_e, ac_s2_abs):+.6f}"
    )
    print(
        f"corr({ABS_DELTA_E_LABEL}, max AC) = "
        f"{_safe_corrcoef(abs_delta_e, ac_max_abs):+.6f}"
    )

    scatter_specs = [
        (
            abs_delta_e,
            ac_n_abs,
            ac_s2_abs,
            ABS_DELTA_E_LABEL,
            "|Var(N)|",
            "|Var(S^2)|",
            f"{title_prefix}: {ABS_DELTA_E_LABEL} vs |Var(N)| (color=|Var(S^2)|)",
            f"{slug}_deltae_vs_var_n_colored_by_var_s2.svg",
        ),
        (
            abs_delta_e,
            ac_s2_abs,
            ac_n_abs,
            ABS_DELTA_E_LABEL,
            "|Var(S^2)|",
            "|Var(N)|",
            f"{title_prefix}: {ABS_DELTA_E_LABEL} vs |Var(S^2)| (color=|Var(N)|)",
            f"{slug}_deltae_vs_var_s2_colored_by_var_n.svg",
        ),
    ]

    for (
        x_values,
        y_values,
        color_values,
        xlabel,
        ylabel,
        cbar_label,
        title,
        filename,
    ) in scatter_specs:
        figure, axis = plt.subplots(figsize=(6.8, 4.2))
        scatter = axis.scatter(
            x_values,
            y_values,
            c=color_values,
            cmap="plasma",
            s=34,
            alpha=0.85,
        )
        _apply_screening_axis_style(
            axis,
            xlabel=xlabel,
            ylabel=ylabel,
        )
        _apply_title(axis, title, fontsize=SCREENING_TITLE_FONTSIZE)
        axis.grid(True, alpha=0.3)
        color_bar = figure.colorbar(scatter, ax=axis)
        color_bar.set_label(cbar_label, fontsize=SCREENING_COLORBAR_LABEL_FONTSIZE)
        color_bar.ax.tick_params(labelsize=SCREENING_COLORBAR_TICK_FONTSIZE)
        figure.tight_layout()
        _finalize_figure(
            figure=figure,
            output_dir=output_dir,
            filename=filename,
        )

    figure = plt.figure(figsize=(7.0, 5.4))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(ac_n_abs, ac_s2_abs, abs_delta_e, s=20, alpha=0.8)
    axis.set_xlabel("|Var(N)|", fontsize=SCREENING_AXIS_LABEL_FONTSIZE)
    axis.set_ylabel("|Var(S^2)|", fontsize=SCREENING_AXIS_LABEL_FONTSIZE)
    axis.set_zlabel(ABS_DELTA_E_LABEL, fontsize=SCREENING_AXIS_LABEL_FONTSIZE)
    axis.tick_params(axis="both", labelsize=SCREENING_AXIS_TICK_FONTSIZE)
    axis.tick_params(axis="z", labelsize=SCREENING_AXIS_TICK_FONTSIZE)
    _apply_title(
        axis,
        f"{title_prefix}: 3D scatter of AC pair vs {ABS_DELTA_E_LABEL}",
        fontsize=SCREENING_TITLE_FONTSIZE,
    )
    figure.tight_layout()
    _finalize_figure(
        figure=figure,
        output_dir=output_dir,
        filename=f"{slug}_ac_pair_vs_deltae_3d.svg",
    )

    heatmap_specs = [
        (
            ac_n_abs,
            "var_n",
            "Recall from |Var(N)|",
            "FPR from |Var(N)|",
        ),
        (
            ac_s2_abs,
            "var_s2",
            "Recall from |Var(S^2)|",
            "FPR from |Var(S^2)|",
        ),
        (
            ac_max_abs,
            "max_ac",
            "Recall from max(|Var(N)|, |Var(S^2)|)",
            "FPR from max(|Var(N)|, |Var(S^2)|)",
        ),
    ]

    for ac_values, suffix, recall_title, fpr_title in heatmap_specs:
        recall, false_positive_rate = _compute_screening_metrics(
            abs_delta_e,
            ac_values,
            delta_e_thresholds=delta_e_thresholds_array,
            ac_thresholds=ac_thresholds_array,
        )
        _plot_screening_heatmap(
            recall,
            recall_title,
            "magma",
            delta_e_thresholds=delta_e_thresholds_array,
            ac_thresholds=ac_thresholds_array,
            output_dir=output_dir,
            filename=f"{slug}_recall_{suffix}.svg",
        )
        _plot_screening_heatmap(
            false_positive_rate,
            fpr_title,
            "magma_r",
            delta_e_thresholds=delta_e_thresholds_array,
            ac_thresholds=ac_thresholds_array,
            output_dir=output_dir,
            filename=f"{slug}_fpr_{suffix}.svg",
        )


def display_z2lgt_perturbation_scan_report(
    payload: dict[str, Any],
    *,
    output_dir: Path | None = None,
    title_prefix: str,
    file_stem: str,
    aggregate_label_override: str | None = None,
) -> None:
    perturb_results = list(payload["perturbations"])
    best_result = payload["best"]
    aggregate_label = str(
        aggregate_label_override
        or payload.get("aggregate_label")
        or best_result.get("aggregate_label")
        or "aggregate"
    )
    aggregate_key = str(payload.get("aggregate_key") or aggregate_label)
    star_names = payload.get("star_names") or sorted(
        (best_result.get("named_abs_variances") or best_result["star_variances"])
    )

    def _z2lgt_abs_variance(item: dict[str, Any]) -> float:
        if "aggregate_abs_variance" in item:
            return float(item["aggregate_abs_variance"])
        return float(item["ac_abs"])

    abs_delta_e = np.asarray(
        [float(item["abs_delta_e"]) for item in perturb_results],
        dtype=float,
    )
    ac_abs = np.asarray(
        [_z2lgt_abs_variance(item) for item in perturb_results],
        dtype=float,
    )
    baseline_abs_delta_e = abs(
        float(best_result["objective_value"]) - float(payload["exact_energy"])
    )
    baseline_ac_abs = _z2lgt_abs_variance(best_result)

    print(f"Loaded {len(perturb_results)} perturbations")

    for star_name in star_names:
        star_label = str(star_name)
        if "named_abs_variances" in perturb_results[0]:
            star_ac_abs = np.asarray(
                [
                    float(item["named_abs_variances"][star_label])
                    for item in perturb_results
                ],
                dtype=float,
            )
            baseline_star_ac_abs = float(best_result["named_abs_variances"][star_label])
        else:
            star_ac_abs = np.asarray(
                [float(item["star_variances"][star_label]) for item in perturb_results],
                dtype=float,
            )
            baseline_star_ac_abs = float(best_result["star_variances"][star_label])
        plot_abs_delta_e = np.concatenate(
            [abs_delta_e, np.asarray([baseline_abs_delta_e], dtype=float)]
        )
        plot_star_ac_abs = np.concatenate(
            [star_ac_abs, np.asarray([baseline_star_ac_abs], dtype=float)]
        )
        corr = _safe_corrcoef(abs_delta_e, star_ac_abs)
        print(f"corr({ABS_DELTA_E_LABEL}, |Var({star_label})|) = {corr:+.6f}")

        figure, axis = plt.subplots(figsize=(6.8, 4.2))
        axis.scatter(plot_abs_delta_e, plot_star_ac_abs, s=16, alpha=0.75)
        _apply_correlation_axis_style(
            axis,
            xlabel=ABS_DELTA_E_AXIS_LABEL,
            ylabel=f"|Var({star_label})|",
        )
        _apply_title(
            axis, f"{title_prefix}: {ABS_DELTA_E_LABEL} vs |Var({star_label})|"
        )
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        _finalize_figure(
            figure=figure,
            output_dir=output_dir,
            filename=f"{_slugify_title(file_stem)}_deltae_vs_var_{_slugify_title(star_label)}.svg",
        )

    plot_abs_delta_e = np.concatenate(
        [abs_delta_e, np.asarray([baseline_abs_delta_e], dtype=float)]
    )
    plot_ac_abs = np.concatenate([ac_abs, np.asarray([baseline_ac_abs], dtype=float)])
    corr = _safe_corrcoef(abs_delta_e, ac_abs)
    print(f"corr({ABS_DELTA_E_LABEL}, {aggregate_label}) = {corr:+.6f}")

    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    axis.scatter(plot_abs_delta_e, plot_ac_abs, s=16, alpha=0.75)
    _apply_correlation_axis_style(
        axis,
        xlabel=ABS_DELTA_E_AXIS_LABEL,
        ylabel=aggregate_label,
    )
    _apply_title(axis, f"{title_prefix}: {ABS_DELTA_E_LABEL} vs {aggregate_label}")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _finalize_figure(
        figure=figure,
        output_dir=output_dir,
        filename=f"{_slugify_title(file_stem)}_deltae_vs_var_{_slugify_title(aggregate_key)}.svg",
    )
