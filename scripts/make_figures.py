"""Regenerate every figure from saved checkpoints and results CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import torch

from src import config
from src.evaluate import make_test_datasets
from src.model import load_model
from src.plotting import (
    BAR_STYLE, COMPACT_STYLE, apply_publication_style, plot_accuracy_comparison,
    plot_predictions, plot_prior_samples, plot_real_comparison,
)
from src.prior import sample_from_prior


def main() -> None:
    """Render prior samples, prediction maps, synthetic and real comparisons."""
    parser = argparse.ArgumentParser(description="Make door-22 figures.")
    parser.add_argument("--checkpoint-dir", default=str(config.CHECKPOINTS_DIR))
    parser.add_argument("--metrics", default=str(config.METRICS_PATH))
    parser.add_argument("--metrics-real", default=str(config.METRICS_REAL_PATH))
    parser.add_argument("--figures-dir", default=str(config.FIGURES_DIR))
    args = parser.parse_args()

    apply_publication_style(COMPACT_STYLE)

    checkpoint_dir = Path(args.checkpoint_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    for prior in ("lines", "wave", "noisy_labels", "class_imbalance"):
        torch.manual_seed(config.SEED)
        x, y, _, boundary = sample_from_prior(4, prior=prior)
        plot_prior_samples(
            x, y, boundary,
            title=f"Samples From The {prior.replace('_', ' ').title()} Prior",
            output=figures_dir / f"prior_samples_{prior}",
        )

    datasets = make_test_datasets()
    for run_name in config.RUNS:
        checkpoint_path = checkpoint_dir / f"{run_name}.pt"
        if not checkpoint_path.exists():
            print(f"skip {run_name}: missing {checkpoint_path}")
            continue
        checkpoint, model = load_model(checkpoint_path)
        if checkpoint.get("n_features", 2) != 2:
            print(f"skip prediction map for {run_name}: {checkpoint['n_features']} features")
            continue
        plot_predictions(
            model, datasets,
            title=(f"{run_name.replace('_', ' ').title()} · "
                   f"{checkpoint['prior'].replace('_', ' ').title()} Prior · "
                   f"Emb {checkpoint['emb']}, {checkpoint['layers']} Layers, "
                   f"{checkpoint['steps']} Steps"),
            output=figures_dir / f"predictions_{run_name}",
        )

    metrics_path = Path(args.metrics)
    if metrics_path.exists():
        plot_accuracy_comparison(
            pd.read_csv(metrics_path), output=figures_dir / "accuracy_comparison"
        )
    else:
        print(f"skip synthetic comparison: missing {metrics_path}")

    metrics_real_path = Path(args.metrics_real)
    if metrics_real_path.exists():
        apply_publication_style(BAR_STYLE)
        plot_real_comparison(
            pd.read_csv(metrics_real_path),
            output=figures_dir / "real_accuracy_comparison",
        )
    else:
        print(f"skip real comparison: missing {metrics_real_path}")


if __name__ == "__main__":
    main()
