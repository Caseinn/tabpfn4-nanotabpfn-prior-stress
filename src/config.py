"""Project-wide constants: paths, seed and the registered runs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CHECKPOINTS_DIR = ROOT / "checkpoints"

METRICS_PATH = RESULTS_DIR / "metrics.csv"
METRICS_REAL_PATH = RESULTS_DIR / "metrics_real.csv"
SEED = 42


@dataclass(frozen=True)
class Run:
    """One pretraining run of nanoTabPFN.

    A variant run keeps its reference baseline's architecture, steps, seed and
    batch size and changes only the prior. That keeps every hypothesis isolated
    to a single knob and comparable run-for-run.

    Attributes:
        name: Run identifier, also the checkpoint and figure stem.
        prior: Prior name registered in :mod:`src.prior`.
        emb: Embedding width.
        layers: Number of TransformerLayer blocks.
        steps: Number of pretraining steps.
        lr: Peak AdamW learning rate.
        heads: Attention heads per TransformerLayer.
        batch_size: Tables sampled per pretraining step.
        reference: Baseline run this variant is compared against, if any.
    """

    name: str
    prior: str
    emb: int
    layers: int
    steps: int
    lr: float = 1e-3
    heads: int = 4
    batch_size: int = 32
    reference: str | None = None


BASELINE_RUNS: dict[str, Run] = {
    run.name: run
    for run in (
        Run("small_lines", "lines", emb=48, layers=2, steps=750),
        Run("small_wave", "wave", emb=48, layers=2, steps=750),
        Run("large_wave", "wave", emb=96, layers=3, steps=2500),
    )
}

VARIANT_RUNS: dict[str, Run] = {
    run.name: run
    for run in (
        Run("var_irrelevant", "irrelevant_features", emb=48, layers=2, steps=750,
            reference="small_wave"),
        Run("var_noisy", "noisy_labels", emb=48, layers=2, steps=750,
            reference="small_wave"),
        Run("var_imbalance", "class_imbalance", emb=48, layers=2, steps=750,
            reference="small_wave"),
    )
}

RUNS: dict[str, Run] = {**BASELINE_RUNS, **VARIANT_RUNS}
