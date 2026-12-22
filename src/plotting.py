"""Publication-quality matplotlib helpers following the figures4papers house style.

The look is taken directly from the ``figure_*`` scripts in Chen Liu's
``figures4papers`` repository (https://github.com/ChenLiu-1996/figures4papers):

- ``figure_ImmunoStruct/plot_bars.py`` and ``figure_CellSpliceNet/plot_comparison.py``:
  large comparison bars (font 24, axes linewidth 3, semantic blue/green/red/neutral
  colors, value annotations above bars, hidden x ticks where the legend names the
  series, and a dedicated legend-only axis via ``ax.set_axis_off()``).
- ``figure_Cflows/plot_comparison_Trajectory.py`` and ``figure_VIGIL/plot_ablation.py``:
  ultra-wide canvases, per-series colors from the same palette, linewidth 3 lines
  with 10pt markers, and 300 dpi PNG/PDF export.
- ``figure_ophthal_review/plot_trend.py`` and ``plot_composition.py``: compact
  analytic panels (font 15-16, axes linewidth 2) and ``tight_layout(pad=2)``.

Shared rcParams across those scripts: Helvetica-first sans-serif type, hidden
top/right spines, frameless legends, no grid, editable vector text,
``tight_layout(pad=2)`` and 300 dpi (600 for dense bars) export.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.evaluate import DATASET_NAMES, make_test_datasets, predict_proba

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#767676",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

DEFAULT_COLORS = [
    PALETTE["blue_main"],
    PALETTE["green_3"],
    PALETTE["red_strong"],
    PALETTE["teal"],
    PALETTE["violet"],
    PALETTE["neutral"],
]

DEFAULT_LINESTYLES = ["-", "--", "-.", ":"]
DEFAULT_MARKERS = ["o", "s", "^", "D"]

SUPPORTED_FORMATS = ("pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff")

CLASS_STYLES = {
    0: {"color": PALETTE["blue_main"], "marker": "x"},
    1: {"color": PALETTE["red_strong"], "marker": "o"},
}

PROB_CMAP = LinearSegmentedColormap.from_list(
    "blue_white_red",
    ["#C4D8EC", "#E8F0F8", "#FFFFFF", "#FAEBE9", "#EFC7C4"],
)

DATASET_LABELS = {
    "line": "Line",
    "slow_sine": "Slow Sine",
    "sine_fast_wave": "Sine + Fast Wave",
    "mean": "Mean",
}

MODEL_LABELS = {
    "large_wave": "Large Wave",
    "small_wave": "Small Wave",
    "small_lines": "Small Lines",
    "var_irrelevant": "Irrelevant Features",
    "var_noisy": "Noisy Labels",
    "var_imbalance": "Class Imbalance",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}

MODEL_COLORS = {
    "large_wave": PALETTE["blue_main"],
    "small_wave": PALETTE["blue_secondary"],
    "small_lines": PALETTE["green_3"],
    "var_irrelevant": PALETTE["teal"],
    "var_noisy": PALETTE["violet"],
    "var_imbalance": PALETTE["red_strong"],
    "logistic_regression": PALETTE["red_2"],
    "random_forest": PALETTE["neutral_dark"],
}

REAL_CONDITION_LABELS = {
    "clean": "Clean",
    "distractors": "Distractors",
    "label_noise": "Label Noise",
    "imbalance": "Imbalance",
}


@dataclass(frozen=True)
class FigureStyle:
    """Typography and spine settings for publication figures.

    Attributes:
        font_size: Base font size in points.
        axes_linewidth: Width of the remaining axis spines.
        use_tex: Whether to render text with LaTeX (requires a LaTeX install).
        font_family: Fallback sans-serif font stack.
    """

    font_size: int = 16
    axes_linewidth: float = 2.5
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Helvetica", "Arial", "DejaVu Sans", "sans-serif")


COMPACT_STYLE = FigureStyle(font_size=15, axes_linewidth=2.0)
BAR_STYLE = FigureStyle(font_size=24, axes_linewidth=3.0)


def apply_publication_style(style: FigureStyle | None = None) -> None:
    """Apply the figures4papers rcParams to matplotlib.

    Args:
        style: Optional :class:`FigureStyle`; defaults are used when omitted.
    """
    style = style or FigureStyle()
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(style.font_family),
            "font.size": style.font_size,
            "axes.linewidth": style.axes_linewidth,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.grid": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "text.usetex": style.use_tex,
        }
    )


def create_subplots(
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] | None = None,
    **kwargs,
) -> tuple[Figure, np.ndarray]:
    """Create a figure and return a flattened array of axes.

    Args:
        nrows: Number of subplot rows.
        ncols: Number of subplot columns.
        figsize: Figure size in inches.
        **kwargs: Forwarded to :func:`matplotlib.pyplot.subplots`.

    Returns:
        ``(fig, axes)`` where ``axes`` is a 1D array of length ``nrows * ncols``.
    """
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    axes_array = np.atleast_1d(axes).ravel()
    return fig, axes_array


def make_trend(
    ax: Axes,
    x: np.ndarray,
    y_series: list[np.ndarray],
    labels: list[str],
    colors: list[str] | None = None,
    styles: list[dict] | None = None,
    ylabel: str | None = None,
    xlabel: str | None = None,
    show_shadow: bool = True,
    linewidth: float = 3.0,
    markersize: float = 10.0,
) -> None:
    """Plot one or more line series on ``ax`` with figures4papers styling.

    Args:
        ax: Target axes.
        x: Shared x values, shape ``(n_points,)``.
        y_series: One array per series; 1D ``(n_points,)`` or 2D
            ``(n_repeats, n_points)`` for a mean/std band.
        labels: Legend label per series.
        colors: Optional color per series; defaults to :data:`DEFAULT_COLORS`.
        styles: Optional style dicts (``color``/``linestyle``/``marker``) that
            override the defaults per series.
        ylabel: Optional y-axis label.
        xlabel: Optional x-axis label.
        show_shadow: Draw a mean/std band when a series is 2D.
        linewidth: Line width for every series.
        markersize: Marker size for every series.

    Raises:
        ValueError: If series/label counts differ or lengths do not match ``x``.
    """
    x = np.asarray(x)
    if len(y_series) != len(labels):
        raise ValueError("y_series and labels must have the same length")
    colors = colors or DEFAULT_COLORS
    for index, (series, label) in enumerate(zip(y_series, labels)):
        values = np.asarray(series)
        if values.ndim == 2:
            if values.shape[1] != x.shape[0]:
                raise ValueError("every series must match the length of x")
            center = values.mean(axis=0)
            spread = values.std(axis=0)
        elif values.ndim == 1 and values.shape[0] == x.shape[0]:
            center = values
            spread = None
        else:
            raise ValueError("every series must be 1D (n_points,) or 2D (n_repeats, n_points)")
        style = {
            "color": colors[index % len(colors)],
            "linestyle": "-",
            "marker": "o",
        }
        if styles is not None:
            style.update(styles[index])
        if show_shadow and spread is not None:
            ax.fill_between(
                x, center - spread, center + spread,
                color=style["color"], alpha=0.2, linewidth=0,
            )
        ax.plot(x, center, linewidth=linewidth, markersize=markersize,
                label=label, **style)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def annotate_bars(
    ax: Axes,
    bars,
    fmt: str = "{:.2f}",
    fontsize: float | None = None,
    padding: float = 3,
    rotation: float = 0,
) -> None:
    """Write each bar's height above it.

    Args:
        ax: Target axes.
        bars: ``BarContainer`` returned by ``bar``/``barh`` helpers.
        fmt: Format string applied to each bar height.
        fontsize: Annotation size; defaults to ``0.6 * font.size``.
        padding: Offset in points between bar top and text.
        rotation: Text rotation in degrees.
    """
    if fontsize is None:
        fontsize = 0.6 * matplotlib.rcParams["font.size"]
    for bar in bars:
        ax.annotate(
            fmt.format(bar.get_height()),
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, padding),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=rotation,
            fontsize=fontsize,
            color="black",
        )


def make_grouped_bar(
    ax: Axes,
    categories: list[str],
    series: list[np.ndarray],
    labels: list[str],
    ylabel: str = "Value",
    colors: list[str] | None = None,
    annotate: bool = False,
    width: float = 0.8,
) -> object:
    """Render grouped bars with one bar per series in each category.

    Args:
        ax: Target axes.
        categories: Category (x-axis) labels.
        series: One numeric array per series, each of length ``len(categories)``.
        labels: Legend label per series.
        ylabel: Y-axis label.
        colors: Optional color per series; defaults to :data:`DEFAULT_COLORS`.
        annotate: Whether to print values above every bar.
        width: Total width of one category group.

    Returns:
        The last :class:`matplotlib.container.BarContainer` (use with
        :func:`annotate_bars`).

    Raises:
        ValueError: If counts or lengths do not match ``categories``.
    """
    categories = list(categories)
    if len(series) != len(labels):
        raise ValueError("series and labels must have the same length")
    arrays = [np.asarray(values, dtype=float) for values in series]
    for values in arrays:
        if values.ndim != 1 or values.shape[0] != len(categories):
            raise ValueError("every series must match the number of categories")
    n_series = len(arrays)
    bar_width = width / max(1, n_series)
    x = np.arange(len(categories))
    colors = colors or DEFAULT_COLORS
    containers = []
    for index, (values, label) in enumerate(zip(arrays, labels)):
        offset = (index - (n_series - 1) / 2) * bar_width
        container = ax.bar(
            x + offset, values, bar_width, label=label,
            color=colors[index % len(colors)],
        )
        containers.append(container)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    if annotate:
        for container in containers:
            annotate_bars(ax, container, fmt="{:.3f}")
    return containers[-1] if containers else None


def make_heatmap(
    ax: Axes,
    matrix: np.ndarray,
    x_labels: list[str] | None = None,
    y_labels: list[str] | None = None,
    cmap: str = "magma",
    cbar_label: str | None = None,
    annotate: bool = False,
) -> object:
    """Render a 2D heatmap with optional labels, annotations and colorbar.

    Args:
        ax: Target axes.
        matrix: 2D numeric array.
        x_labels: Optional column labels.
        y_labels: Optional row labels.
        cmap: Matplotlib colormap name.
        cbar_label: Optional colorbar label.
        annotate: Whether to annotate every cell with its value.

    Returns:
        The image returned by :meth:`matplotlib.axes.Axes.imshow`.

    Raises:
        ValueError: If ``matrix`` is not 2D or label counts do not match.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D")
    if x_labels is not None and len(x_labels) != matrix.shape[1]:
        raise ValueError("x_labels must match the number of columns")
    if y_labels is not None and len(y_labels) != matrix.shape[0]:
        raise ValueError("y_labels must match the number of rows")
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    if x_labels is not None:
        ax.set_xticks(np.arange(len(x_labels)), labels=x_labels)
    if y_labels is not None:
        ax.set_yticks(np.arange(len(y_labels)), labels=y_labels)
    colorbar = ax.figure.colorbar(image, ax=ax)
    if cbar_label:
        colorbar.set_label(cbar_label)
    if annotate:
        threshold = np.nanmean(matrix) if matrix.size else 0.0
        for (row, col), value in np.ndenumerate(matrix):
            color = "black" if value > threshold else "white"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", color=color)
    return image


def make_scatter(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    label: str | None = None,
    color: str | None = None,
    size: float = 50,
    alpha: float = 0.7,
) -> None:
    """Scatter one series on ``ax``.

    Args:
        ax: Target axes.
        x: X values, 1D.
        y: Y values, 1D and the same length as ``x``.
        label: Optional legend label.
        color: Optional marker color; defaults to ``PALETTE["blue_main"]``.
        size: Marker area in points squared.
        alpha: Marker opacity.

    Raises:
        ValueError: If ``x`` and ``y`` are not equal-length 1D arrays.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be equal-length 1D arrays")
    ax.scatter(x, y, label=label, s=size, alpha=alpha,
               color=color or PALETTE["blue_main"])


def finalize_figure(
    fig: Figure,
    out_path: str | Path | None,
    formats: list[str] | None = None,
    dpi: int = 300,
    close: bool = True,
    pad: float = 2.0,
    bbox_inches: str | None = None,
) -> list[Path]:
    """Lay out and export a figure using figures4papers conventions.

    Args:
        fig: Figure to export.
        out_path: Base output path; extension is replaced per format. When
            ``None`` the figure is returned unclosed for interactive use.
        formats: Output formats such as ``["png", "pdf"]``; defaults to the
            extension of ``out_path`` when supported, else ``["png", "pdf"]``.
        dpi: Raster resolution for bitmap formats.
        close: Whether to close the figure after saving.
        pad: Padding passed to ``fig.tight_layout`` before saving.
        bbox_inches: Optional ``bbox_inches`` forwarded to ``savefig``.

    Returns:
        Paths of the files written (empty when ``out_path`` is ``None``).

    Raises:
        ValueError: If an unsupported format is requested.
    """
    if out_path is None:
        return []
    base = Path(out_path)
    if formats is None:
        suffix = base.suffix.lstrip(".").lower()
        formats = [suffix] if suffix in SUPPORTED_FORMATS else ["png", "pdf"]
    formats = [fmt.lower().lstrip(".") for fmt in formats]
    unsupported = [fmt for fmt in formats if fmt not in SUPPORTED_FORMATS]
    if unsupported:
        raise ValueError(f"unsupported format(s): {unsupported}")
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=pad)
    written: list[Path] = []
    for fmt in formats:
        target = base.with_suffix(f".{fmt}")
        fig.savefig(target, dpi=dpi, bbox_inches=bbox_inches)
        written.append(target)
    if close:
        plt.close(fig)
    return written


def _scatter_classes(ax: Axes, points: np.ndarray, labels: np.ndarray,
                     size: float = 44) -> None:
    """Scatter class 0 as blue crosses and class 1 as red dots."""
    for cls, style in CLASS_STYLES.items():
        mask = labels == cls
        filled = style["marker"] == "o"
        ax.scatter(
            points[mask, 0], points[mask, 1],
            color=style["color"], marker=style["marker"],
            s=size if filled else size * 0.9,
            edgecolor="white" if filled else None,
            linewidth=0.8 if filled else 1.5, zorder=4,
        )


def _class_legend() -> list[Line2D]:
    """Frameless legend handles for the two context classes."""
    return [
        Line2D([], [], linestyle="none", marker=CLASS_STYLES[0]["marker"],
               color=CLASS_STYLES[0]["color"], markersize=10,
               markeredgewidth=2.0, label="Class 0"),
        Line2D([], [], linestyle="none", marker=CLASS_STYLES[1]["marker"],
               color=CLASS_STYLES[1]["color"], markersize=10,
               markerfacecolor=CLASS_STYLES[1]["color"],
               markeredgecolor="white", markeredgewidth=1.5, label="Class 1"),
    ]


def _finish(ax: Axes, title: str | None = None) -> None:
    """Apply shared axis limits, labels and an optional panel title."""
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xticks(np.arange(-3, 4))
    ax.set_yticks(np.arange(-3, 4))
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    font = matplotlib.rcParams["font.size"]
    ax.tick_params(labelsize=font, length=6, width=1.5)
    if title:
        ax.set_title(title, fontsize=font * 1.25, pad=10)


def plot_prior_samples(x, y, boundary, title=None, output=None):
    """Plot synthetic tables with their true decision boundary.

    Args:
        x: Tensor ``(count, rows, 2)`` of table points.
        y: Tensor ``(count, rows)`` of labels.
        boundary: Callable mapping ``x1`` to the true boundary ``x2``.
        title: Optional suptitle.
        output: Optional path stem; saved as ``.png`` and ``.pdf``.

    Returns:
        The figure (closed when exported).
    """
    apply_publication_style(COMPACT_STYLE)
    font = matplotlib.rcParams["font.size"]
    count = x.shape[0]
    cols = 2
    rows = int(np.ceil(count / cols))
    fig = plt.figure(figsize=(5.4 * cols, 4.8 * rows + 0.55))
    grid_spec = fig.add_gridspec(rows + 1, cols,
                                 height_ratios=[0.075, *([1.0] * rows)])
    ax_legend = fig.add_subplot(grid_spec[0, :])
    ax_legend.set_axis_off()
    ax_legend.legend(handles=_class_legend(), loc="center", ncol=2,
                     fontsize=font, frameon=False, handletextpad=0.4,
                     columnspacing=2.0)
    grid = torch.linspace(-3, 3, 200)
    for index in range(rows * cols):
        row, col = divmod(index, cols)
        ax = fig.add_subplot(grid_spec[row + 1, col])
        if index >= count:
            ax.set_axis_off()
            continue
        _scatter_classes(ax, x[index].numpy(), y[index].numpy())
        ax.plot(grid.numpy(), boundary(grid)[index].detach().numpy(),
                "--", color="black", linewidth=2.5)
        _finish(ax, f"Table {index + 1}")
    if title:
        fig.suptitle(title, fontsize=font * 1.3)
    finalize_figure(fig, output)
    return fig


def plot_predictions(model, datasets=None,
                     title="Predictions On The Three Test Datasets",
                     output=None):
    """Plot predicted class probability around the labeled context points.

    Args:
        model: Trained :class:`NanoTabPFN`.
        datasets: Evaluation datasets; defaults to :func:`make_test_datasets`.
        title: Optional suptitle.
        output: Optional path stem; saved as ``.png`` and ``.pdf``.

    Returns:
        The figure (closed when exported).
    """
    apply_publication_style(COMPACT_STYLE)
    font = matplotlib.rcParams["font.size"]
    datasets = datasets or make_test_datasets()
    grid_1d = torch.linspace(-3, 3, 121)
    grid_x1, grid_x2 = torch.meshgrid(grid_1d, grid_1d, indexing="ij")
    grid = torch.stack([grid_x1.reshape(-1), grid_x2.reshape(-1)], dim=-1)

    n_datasets = len(datasets)
    fig = plt.figure(figsize=(5.4 * n_datasets, 5.4 + 0.75 + 0.4))
    grid_spec = fig.add_gridspec(3, n_datasets,
                                 height_ratios=[0.075, 1.0, 0.055])
    ax_legend = fig.add_subplot(grid_spec[0, :])
    ax_legend.set_axis_off()
    ax_legend.legend(handles=_class_legend(), loc="center", ncol=2,
                     fontsize=font, frameon=False, handletextpad=0.4,
                     columnspacing=2.0)
    contour = None
    for index, data in enumerate(datasets):
        ax = fig.add_subplot(grid_spec[1, index])
        probs = predict_proba(
            model, data["x_context"], data["y_context"], grid
        )[:, 1].reshape(grid_x1.shape)
        contour = ax.contourf(
            grid_1d.numpy(), grid_1d.numpy(), probs,
            levels=np.linspace(0, 1, 21), cmap=PROB_CMAP, vmin=0, vmax=1,
        )
        _scatter_classes(ax, data["x_context"].numpy(),
                         data["y_context"].numpy())
        _finish(ax, DATASET_LABELS.get(data["name"], data["name"].replace("_", " ").title()))
    if contour is not None:
        colorbar_spec = grid_spec[2, :].subgridspec(
            1, 3, width_ratios=[1.0, 3.2, 1.0]
        )
        cax = fig.add_subplot(colorbar_spec[0, 1])
        colorbar = fig.colorbar(
            contour, cax=cax, orientation="horizontal",
            ticks=[0.0, 0.5, 1.0],
        )
        colorbar.set_ticklabels(["0", "0.5", "1"])
        colorbar.set_label("Predicted P(Class 1)",
                           fontsize=font * 0.85, labelpad=6)
        colorbar.ax.tick_params(labelsize=font * 0.8, length=4, width=1)
        colorbar.outline.set_visible(False)
    if title:
        fig.suptitle(title, fontsize=font * 1.15)
    finalize_figure(fig, output)
    return fig


def plot_accuracy_comparison(metrics, output=None, title=None):
    """Panel-per-dataset bar chart of test accuracy for every scored model.

    Mirrors ``figure_Brainteaser/plot_correctness_by_category.py`` and
    ``figure_ImmunoStruct/plot_bars.py``: one data panel per test dataset,
    one annotated bar per model, hidden x ticks, a shared legend-only panel,
    semantic colors, and y-limits tightened per panel to the observed range.

    Args:
        metrics: Long DataFrame with ``model``, ``dataset`` and ``accuracy``.
        output: Optional path stem; saved as ``.png`` and ``.pdf``.
        title: Optional suptitle; panel titles are the dataset names.

    Returns:
        The figure (closed when exported).
    """
    apply_publication_style(BAR_STYLE)
    pivot = metrics.pivot_table(
        index="model", columns="dataset", values="accuracy", aggfunc="mean"
    )
    columns = [name for name in (*DATASET_NAMES, "mean") if name in pivot.columns]
    pivot = pivot.loc[:, columns]
    models = sorted(pivot.index, key=lambda name: pivot.loc[name, columns].mean(),
                    reverse=True)
    pivot = pivot.loc[models]

    labels = [MODEL_LABELS.get(name, name.replace("_", " ").title()) for name in models]
    colors = [
        MODEL_COLORS.get(name, DEFAULT_COLORS[index % len(DEFAULT_COLORS)])
        for index, name in enumerate(models)
    ]

    font = matplotlib.rcParams["font.size"]
    n_panels = len(columns)
    fig = plt.figure(figsize=(5.2 * n_panels + 4.0, 6.6))
    grid_spec = fig.add_gridspec(
        1, n_panels + 1, width_ratios=[*([1.0] * n_panels), 0.85]
    )
    x = np.arange(len(models))
    for index, dataset_name in enumerate(columns):
        ax = fig.add_subplot(grid_spec[0, index])
        values = pivot[dataset_name].to_numpy(dtype=float)
        containers = ax.bar(x, values, 0.68, label=labels, color=colors)
        rotation = 90 if len(models) > 5 else 0
        annotate_bars(ax, containers, fmt="{:.3f}",
                      fontsize=0.5 * font if rotation else 0.56 * font,
                      rotation=rotation)
        low, high = float(values.min()), float(values.max())
        span = max(high - low, 1e-6)
        lower = max(0.0, low - 0.15 * span)
        upper = min(1.0, high + 0.35 * span) if high <= 1.0 else high + 0.2 * span
        if upper <= high:
            upper = high + 0.05 * span
        ax.set_ylim(lower, upper)
        ax.set_title(
            DATASET_LABELS.get(dataset_name,
                               dataset_name.replace("_", " ").title()),
                     fontsize=font * 1.2, pad=18)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="y", labelsize=font * 0.9, length=10, width=2)
        if index == 0:
            ax.set_ylabel("Test Accuracy", fontsize=font * 1.4, labelpad=12)

    handles, legend_labels = ax.get_legend_handles_labels()
    ax_legend = fig.add_subplot(grid_spec[0, n_panels])
    ax_legend.set_axis_off()
    ax_legend.legend(handles, legend_labels, loc="center", fontsize=font,
                     frameon=False)
    if title:
        fig.suptitle(title, fontsize=font * 1.15)
    finalize_figure(fig, output)
    return fig


def plot_real_comparison(metrics, output=None,
                         title="Balanced Accuracy On Four Real Datasets",
                         metric="balanced_accuracy"):
    """Condition-by-condition bar panels on the real-data stress tests.

    Mirrors ``figure_CellSpliceNet/plot_comparison.py`` and
    ``figure_Brainteaser/plot_correctness_by_category.py``: one panel per
    evaluation condition, one annotated bar per model (mean over the four
    datasets, error bar = std across datasets), hidden x ticks, per-panel
    titles, a shared legend-only panel, and colors from the semantic palette.

    Args:
        metrics: Long DataFrame with ``model``, ``condition``, ``dataset`` and
            ``metric`` columns.
        output: Optional path stem; saved as ``.png`` and ``.pdf``.
        title: Optional suptitle.
        metric: Column to plot (``"balanced_accuracy"`` or ``"accuracy"``).

    Returns:
        The figure (closed when exported).

    Raises:
        ValueError: If ``metrics`` has no known real-data conditions.
    """
    apply_publication_style(BAR_STYLE)
    conditions = [
        name for name in REAL_CONDITION_LABELS
        if name in set(metrics["condition"])
    ]
    if not conditions:
        raise ValueError("metrics has no known real-data conditions")

    overall = metrics.groupby("model")[metric].mean()
    models = sorted(overall.index, key=lambda name: overall[name], reverse=True)
    labels = [MODEL_LABELS.get(name, name.replace("_", " ").title()) for name in models]
    colors = [
        MODEL_COLORS.get(name, DEFAULT_COLORS[index % len(DEFAULT_COLORS)])
        for index, name in enumerate(models)
    ]

    means, spreads = {}, {}
    for condition in conditions:
        subset = metrics[metrics["condition"] == condition]
        for model_name in models:
            scores = (subset[subset["model"] == model_name]
                      .groupby("dataset")[metric].mean())
            values = scores.to_numpy(dtype=float)
            if values.size == 0:
                values = np.array([np.nan])
            means[(condition, model_name)] = float(np.nanmean(values))
            spreads[(condition, model_name)] = (
                float(np.nanstd(values, ddof=1)) if values.size > 1 else 0.0
            )

    low = min(means.values())
    high_err = max(means[key] + spreads[key] for key in means)
    span = max(high_err - low, 1e-6)
    lower = max(0.0, low - 0.15 * span)
    upper = min(1.0, high_err + 0.35 * span) if high_err <= 1.0 else high_err + 0.2 * span
    if upper <= high_err:
        upper = high_err + 0.05 * span

    font = matplotlib.rcParams["font.size"]
    n_panels = len(conditions)
    fig = plt.figure(figsize=(8.4 * n_panels + 7.0, 7.5))
    grid_spec = fig.add_gridspec(
        1, n_panels + 1, width_ratios=[*([1.0] * n_panels), 0.85]
    )
    x = np.arange(len(models))
    width = 0.72
    for index, condition in enumerate(conditions):
        ax = fig.add_subplot(grid_spec[0, index])
        values = np.array([means[(condition, m)] for m in models])
        errors = np.array([spreads[(condition, m)] for m in models])
        holders = ax.bar(
            x, values, width, yerr=errors, capsize=6, label=labels,
            color=colors,
            error_kw={"elinewidth": 2, "capthick": 2},
        )
        for bar, error in zip(holders, errors):
            if np.isnan(bar.get_height()):
                continue
            ax.annotate(
                f"{bar.get_height():.3f}",
                xy=(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + error),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=0.62 * font, color="black",
            )
        ax.set_title(REAL_CONDITION_LABELS[condition],
                     fontsize=font * 1.25, pad=24)
        ax.set_ylim(lower, upper)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=font * 0.9, length=10, width=2)
        if index == 0:
            label = "Balanced Accuracy" if metric == "balanced_accuracy" else "Accuracy"
            ax.set_ylabel(label, fontsize=font * 1.25, labelpad=12)

    handles, legend_labels = ax.get_legend_handles_labels()
    ax_legend = fig.add_subplot(grid_spec[0, n_panels])
    ax_legend.set_axis_off()
    ax_legend.legend(handles, legend_labels, loc="center", fontsize=font,
                     frameon=False)
    if title:
        fig.suptitle(title, fontsize=font * 1.15)
    finalize_figure(fig, output)
    return fig
