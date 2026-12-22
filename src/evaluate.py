"""Evaluation helpers from ``helper.py``, rewritten because the course file is absent.

Follows the lesson description: three fixed synthetic test datasets (a straight
line, a slow sine, a sine plus a fast wave), each with 40 labeled context rows
and a held-out pool of unlabeled rows. ``evaluate_model`` returns mean test
accuracy, ``compare_with_baseline`` scores logistic regression and random forest
on the same 40 labeled rows. Accuracy comes from scikit-learn's
``accuracy_score``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_NAMES = ("line", "slow_sine", "sine_fast_wave")
N_CONTEXT = 40
N_TEST = 400
TEST_SEED = 1234
NOISE_STD = 0.1

BASELINE_LABELS = ("logistic regression", "random forest")
BASELINE_FACTORIES = {
    "logistic regression": lambda: LogisticRegression(max_iter=1000),
    "random forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
}


def _boundary(name, t):
    """True class boundary ``x2 = f(x1)`` for each test dataset."""
    if name == "line":
        return 0.2 + 1.0 * t
    if name == "slow_sine":
        return 1.2 * torch.sin(1.0 * t)
    if name == "sine_fast_wave":
        return 1.0 * torch.sin(1.0 * t) + 0.5 * torch.sin(3.5 * t)
    raise ValueError(f"unknown test dataset {name!r}")


def make_test_datasets(seed=TEST_SEED, noise_std=NOISE_STD,
                       n_context=N_CONTEXT, n_test=N_TEST):
    """Build the three fixed evaluation datasets.

    Args:
        seed: Base seed; dataset ``i`` uses ``seed + i``.
        noise_std: Label-flip noise near the boundary, as in the prior.
        n_context: Labeled rows handed to the model.
        n_test: Unlabeled rows that are scored.

    Returns:
        List of dicts with ``name``, ``x_context``, ``y_context``, ``x_test``
        and ``y_test`` tensors.
    """
    datasets = []
    n_total = n_context + n_test
    for index, name in enumerate(DATASET_NAMES):
        generator = torch.Generator().manual_seed(seed + index)
        x1 = torch.randn(n_total, generator=generator)
        x2 = _boundary(name, x1) + torch.randn(n_total, generator=generator)
        noise = noise_std * torch.randn(n_total, generator=generator)
        y = (x2 + noise > _boundary(name, x1)).float()
        x = torch.stack([x1, x2], dim=-1)
        datasets.append(
            {
                "name": name,
                "x_context": x[:n_context],
                "y_context": y[:n_context],
                "x_test": x[n_context:],
                "y_test": y[n_context:],
            }
        )
    return datasets


def predict_proba(model, x_context, y_context, x_eval):
    """Class probabilities for ``x_eval`` given a labeled context.

    Args:
        model: A :class:`NanoTabPFN` (or compatible) model.
        x_context: ``(n_context, features)`` labeled feature rows.
        y_context: ``(n_context,)`` labels.
        x_eval: ``(n_eval, features)`` rows to predict.

    Returns:
        NumPy array ``(n_eval, 2)`` of class probabilities.
    """
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(
            x_context.unsqueeze(0).to(model_device),
            y_context.unsqueeze(0).to(model_device),
            x_eval.unsqueeze(0).to(model_device),
        )
    return torch.softmax(logits[0], dim=-1).cpu().numpy()


def _sklearn_accuracy(estimator, data):
    """Fit ``estimator`` on one dataset's context rows and score its test rows."""
    estimator.fit(
        data["x_context"].numpy(), data["y_context"].numpy().astype(int)
    )
    return accuracy_score(
        data["y_test"].numpy().astype(int),
        estimator.predict(data["x_test"].numpy()),
    )


def accuracy_per_dataset(model, datasets=None):
    """Test accuracy of one model on each evaluation dataset."""
    datasets = datasets or make_test_datasets()
    accuracies = {}
    for data in datasets:
        probs = predict_proba(
            model, data["x_context"], data["y_context"], data["x_test"]
        )
        accuracies[data["name"]] = float(accuracy_score(
            data["y_test"].numpy(), probs.argmax(axis=1)
        ))
    return accuracies


def evaluate_model(model, datasets=None):
    """Mean test accuracy across the three evaluation datasets."""
    per_dataset = accuracy_per_dataset(model, datasets)
    return float(np.mean(list(per_dataset.values())))


def compare_with_baseline(models, datasets=None):
    """Score models plus logistic regression and random forest on the same context.

    Args:
        models: Mapping of display name to a trained ``NanoTabPFN``.
        datasets: Optional prebuilt datasets.

    Returns:
        DataFrame with one row per predictor: per-dataset accuracy and mean.
    """
    datasets = datasets or make_test_datasets()
    predictors = list(models.items()) + [
        (label, BASELINE_FACTORIES[label]()) for label in BASELINE_LABELS
    ]
    rows = []
    for name, predictor in predictors:
        if name in models:
            accuracies = accuracy_per_dataset(predictor, datasets)
        else:
            accuracies = {
                data["name"]: float(_sklearn_accuracy(predictor, data))
                for data in datasets
            }
        rows.append({"model": name, **accuracies,
                     "mean": float(np.mean(list(accuracies.values())))})
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return frame


def score_real_sets(model, real_sets):
    """Accuracy and balanced accuracy of one model on every real-data condition.

    Args:
        model: Trained :class:`NanoTabPFN`.
        real_sets: Mapping ``condition -> list of task dicts`` from
            :func:`src.real_data.build_real_sets`.

    Returns:
        List of row dicts with ``condition``, ``dataset``, ``accuracy`` and
        ``balanced_accuracy``.
    """
    rows = []
    for condition, tasks in real_sets.items():
        for data in tasks:
            probs = predict_proba(
                model, data["x_context"], data["y_context"], data["x_test"]
            )
            truth = data["y_test"].numpy().astype(int)
            predictions = probs.argmax(axis=1)
            rows.append({
                "condition": condition,
                "dataset": data["name"],
                "accuracy": float(accuracy_score(truth, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
            })
    return rows
