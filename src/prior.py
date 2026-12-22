"""Synthetic priors: the two lesson baselines plus three targeted variants.

The baseline priors are mathematically unchanged from the nanoTabPFN lesson:
a linear or wavy boundary ``x2 = f(x1)`` with points scattered around it and
slightly noisy labels. The variants each change exactly one property of the
prior, aiming at a real-tabular failure mode:

- ``irrelevant_features``: the wave prior plus two distractor columns, columns
  shuffled per table. Targets real tables with irrelevant features.
- ``noisy_labels``: the wave prior with per-table label-flip noise up to 20%.
  Targets real datasets with noisy labels.
- ``class_imbalance``: the wave prior with an under-represented positive class
  (5-25% positives). Targets imbalanced real classification problems.

Each registered prior is one :class:`PriorSpec`, and all of them share the same
sampler. The baselines draw random numbers in the same order as the lesson, so
their output is bit-identical for a given seed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


def _lines_boundary(batch_size):
    """Boundary ``x2 = a + b * x1``, one line per table."""
    a = torch.randn(batch_size, 1)  # intercept ~ N(0, 1)
    b = torch.randn(batch_size, 1)  # slope ~ N(0, 1)
    return lambda t: a + b * t


def _wave_boundary(batch_size):
    """Boundary ``x2 = a + b*x1 + A*sin(w*x1 + phi)``, one curve per table."""
    a = torch.randn(batch_size, 1)                  # intercept ~ N(0, 1)
    b = torch.randn(batch_size, 1)                  # slope ~ N(0, 1)
    amp = 2 * torch.rand(batch_size, 1)             # amplitude ~ U(0, 2)
    w = 0.5 + 4.5 * torch.rand(batch_size, 1)       # frequency ~ U(0.5, 5)
    phi = 2 * torch.pi * torch.rand(batch_size, 1)  # phase ~ U(0, 2 pi)
    return lambda t: a + b * t + amp * torch.sin(w * t + phi)


@dataclass(frozen=True)
class PriorSpec:
    """How one prior turns a batch size into tables.

    Attributes:
        make_boundary: Builds the per-table boundary ``x2 = f(x1)``.
        n_distractors: Extra label-independent feature columns appended.
        shuffle_features: Randomly permute the feature columns of each table.
        max_label_flip: Upper bound of the per-table label-flip probability,
            drawn uniformly in ``[0, max_label_flip]``.
        positive_share: Optional range ``(low, high)`` for the positive-class
            share; the boundary is shifted to hit that prevalence.
    """

    make_boundary: Callable[[int], Callable]
    n_distractors: int = 0
    shuffle_features: bool = False
    max_label_flip: float = 0.0
    positive_share: tuple[float, float] | None = None


PRIORS: dict[str, PriorSpec] = {
    "lines": PriorSpec(_lines_boundary),
    "wave": PriorSpec(_wave_boundary),
    "irrelevant_features": PriorSpec(
        _wave_boundary, n_distractors=2, shuffle_features=True
    ),
    "noisy_labels": PriorSpec(_wave_boundary, max_label_flip=0.2),
    "class_imbalance": PriorSpec(_wave_boundary, positive_share=(0.05, 0.25)),
}


def num_features(prior):
    """Number of feature columns tables from ``prior`` contain."""
    try:
        spec = PRIORS[prior]
    except KeyError as exc:
        raise ValueError(f"unknown prior {prior!r}; choose from {sorted(PRIORS)}") from exc
    return 2 + spec.n_distractors


def _sample_with_spec(spec, batch_size, num_rows, noise_std):
    """Draw tables from one :class:`PriorSpec`; baseline draws stay in lesson order."""
    boundary = spec.make_boundary(batch_size)

    shift = None
    if spec.positive_share is not None:
        low, high = spec.positive_share
        share = low + (high - low) * torch.rand(batch_size, 1)
        # x2 is moved down by Phi^-1(1 - share) so P(y = 1) ~= share.
        shift = torch.sqrt(torch.tensor(2.0)) * torch.erfinv(1 - 2 * share)

    # points scattered around the boundary
    x1 = torch.randn(batch_size, num_rows)
    x2 = boundary(x1) + torch.randn(batch_size, num_rows)
    if shift is not None:
        x2 = x2 - shift
    # class 1 above the boundary, class 0 below (slightly noisy)
    noise = noise_std * torch.randn(batch_size, num_rows)
    y = (x2 + noise > boundary(x1)).float()

    if spec.max_label_flip > 0:
        flip_prob = spec.max_label_flip * torch.rand(batch_size, 1)
        flips = torch.rand(batch_size, num_rows) < flip_prob
        y = torch.where(flips, 1 - y, y)

    # the first n_train rows are labeled, the model predicts the rest
    n_train = torch.randint(10, num_rows - 2, ()).item()

    x = torch.stack([x1, x2], dim=-1)
    if spec.n_distractors:
        distractors = torch.randn(batch_size, num_rows, spec.n_distractors)
        x = torch.cat([x, distractors], dim=-1)
        if spec.shuffle_features:
            n_features = x.shape[-1]
            x = torch.stack([
                x[table][:, torch.randperm(n_features)] for table in range(batch_size)
            ])
    # the boundary is returned only for plotting
    return x, y, n_train, boundary


def sample_from_prior(batch_size, num_rows=50, noise_std=0.1, prior="wave"):
    """Sample a batch of synthetic tables from the selected prior.

    Args:
        batch_size: Number of tables in the batch.
        num_rows: Rows per table.
        noise_std: Label-flip noise near the boundary.
        prior: Prior name from :data:`PRIORS`.

    Returns:
        ``(x, y, n_train, boundary)``: ``x`` is ``(batch, rows, features)``,
        ``y`` is ``(batch, rows)``, ``n_train`` is the labeled-prefix length,
        and ``boundary`` maps ``x1`` to the true ``x2`` (only meaningful for the
        two-feature priors).
    """
    try:
        spec = PRIORS[prior]
    except KeyError as exc:
        raise ValueError(f"unknown prior {prior!r}; choose from {sorted(PRIORS)}") from exc
    return _sample_with_spec(spec, batch_size, num_rows, noise_std)
