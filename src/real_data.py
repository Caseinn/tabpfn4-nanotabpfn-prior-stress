"""Small real binary datasets, cached to ``data/`` and split into in-context tasks.

Four numeric binary-class datasets are used: breast cancer (bundled with
scikit-learn) plus three OpenML datasets. Each evaluation condition produces a
fixed 40-row labeled context and a held-out test set per dataset. Every run
sees the exact same splits, so differences between runs come from the model
alone.

Conditions (all derived from the same real data):
- ``clean``: rows as they are.
- ``distractors``: eight extra columns copied from real columns and shuffled
  across rows, destroying their link to the label.
- ``label_noise``: 10% of context and test labels flipped.
- ``imbalance``: context and test rows resampled to a 10% minority class.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split

from src import config

REAL_DATASETS = ("breast_cancer", "ionosphere", "diabetes", "heart_statlog")
CONDITIONS = ("clean", "distractors", "label_noise", "imbalance")
N_CONTEXT = 40
MAX_TEST = 300
N_DISTRACTORS = 8
LABEL_FLIP_RATE = 0.1
IMBALANCE_SHARE = 0.1
SPLIT_SEED = 42

OPENML_SPECS = {
    "ionosphere": ("ionosphere", "class"),
    "diabetes": ("diabetes", "class"),
    "heart_statlog": ("heart-statlog", "class"),
}


def _fetch_frame(name):
    """Fetch one dataset as a numeric feature frame plus integer ``target``."""
    if name == "breast_cancer":
        frame = load_breast_cancer(as_frame=True).frame
        frame = frame.rename(columns={"target": "target"})
        return frame.dropna()
    openml_name, target_col = OPENML_SPECS[name]
    frame = fetch_openml(openml_name, version=1, as_frame=True, parser="auto").frame
    classes = sorted(frame[target_col].astype(str).unique())
    target = (frame[target_col].astype(str) == classes[-1]).astype(int)
    features = frame.drop(columns=target_col).select_dtypes(include="number")
    out = features.copy()
    out["target"] = target
    return out.dropna()


def ensure_real_datasets(data_dir=None, names=None):
    """Load cached datasets from ``data/``, downloading any missing ones first.

    Args:
        data_dir: Cache directory; defaults to :data:`config.DATA_DIR`.
        names: Optional subset of :data:`REAL_DATASETS`.

    Returns:
        Mapping of dataset name to a DataFrame with numeric feature columns
        and an integer ``target`` column.
    """
    data_dir = data_dir or config.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = OrderedDict()
    for name in names or REAL_DATASETS:
        path = data_dir / f"{name}.csv"
        if path.exists():
            frame = pd.read_csv(path)
        else:
            frame = _fetch_frame(name)
            frame.to_csv(path, index=False)
        frames[name] = frame
    return frames


def _base_split(X, y, seed):
    """Stratified 40-row context plus up to 300 test rows."""
    indices = np.arange(len(y))
    context, rest = train_test_split(
        indices, train_size=N_CONTEXT, stratify=y, random_state=seed
    )
    if len(rest) <= MAX_TEST:
        test = rest
    else:
        test, _ = train_test_split(
            rest, train_size=MAX_TEST, stratify=y[rest], random_state=seed + 1
        )
    return X[context], y[context], X[test], y[test]


def _imbalance_split(X, y, rng):
    """Resample to ~10% minority rows in both context and test."""
    classes, counts = np.unique(y, return_counts=True)
    minority = classes[np.argmin(counts)]
    minority_pool = rng.permutation(np.flatnonzero(y == minority))
    majority_pool = rng.permutation(np.flatnonzero(y != minority))

    n_min_context = max(1, round(N_CONTEXT * IMBALANCE_SHARE))
    n_maj_context = N_CONTEXT - n_min_context
    context = np.concatenate([
        minority_pool[:n_min_context], majority_pool[:n_maj_context],
    ])

    minority_rest = minority_pool[n_min_context:]
    majority_rest = majority_pool[n_maj_context:]
    n_maj_test = min(
        round(MAX_TEST * (1 - IMBALANCE_SHARE)), len(majority_rest)
    )
    n_min_test = min(
        round(n_maj_test * IMBALANCE_SHARE / (1 - IMBALANCE_SHARE)),
        len(minority_rest),
    )
    test = np.concatenate([majority_rest[:n_maj_test], minority_rest[:n_min_test]])
    return X[context], y[context], X[test], y[test]


def _with_distractors(Xc, Xt, rng):
    """Append shuffled copies of real feature columns to context and test rows."""
    n_features = Xc.shape[1]
    joined = np.vstack([Xc, Xt])
    column_choices = rng.integers(0, n_features, size=N_DISTRACTORS)
    extras = np.column_stack([
        rng.permutation(joined[:, column]) for column in column_choices
    ])
    return np.hstack([Xc, extras[:len(Xc)]]), np.hstack([Xt, extras[len(Xc):]])


def _flip_labels(y, rng):
    """Flip each label independently with probability :data:`LABEL_FLIP_RATE`."""
    flipped = y.copy()
    mask = rng.random(len(y)) < LABEL_FLIP_RATE
    flipped[mask] = 1 - flipped[mask]
    return flipped


def _as_task(name, Xc, yc, Xt, yt):
    """Convert one numpy split to the task dict consumed by evaluation."""
    dtype = torch.float32
    return {
        "name": name,
        "x_context": torch.tensor(Xc, dtype=dtype),
        "y_context": torch.tensor(yc, dtype=dtype),
        "x_test": torch.tensor(Xt, dtype=dtype),
        "y_test": torch.tensor(yt, dtype=dtype),
    }


def build_real_sets(seed=SPLIT_SEED, frames=None):
    """Build every condition's fixed split for every real dataset.

    Args:
        seed: Base seed for splits, label flips and distractor shuffles.
        frames: Optional mapping from :func:`ensure_real_datasets`; loaded if omitted.

    Returns:
        Mapping ``condition -> list of task dicts`` in :data:`REAL_DATASETS` order.
    """
    frames = frames or ensure_real_datasets()
    sets = {condition: [] for condition in CONDITIONS}
    for index, name in enumerate(frames):
        frame = frames[name]
        X = frame.drop(columns="target").to_numpy(dtype=np.float32)
        y = frame["target"].to_numpy()

        Xc, yc, Xt, yt = _base_split(X, y, seed + index)
        rng = np.random.default_rng(seed + index)
        Xc_d, Xt_d = _with_distractors(Xc, Xt, rng)
        yc_n, yt_n = _flip_labels(yc, rng), _flip_labels(yt, rng)
        Xc_i, yc_i, Xt_i, yt_i = _imbalance_split(
            X, y, np.random.default_rng(seed + 100 + index)
        )
        sets["clean"].append(_as_task(name, Xc, yc, Xt, yt))
        sets["distractors"].append(_as_task(name, Xc_d, yc, Xt_d, yt))
        sets["label_noise"].append(_as_task(name, Xc, yc_n, Xt, yt_n))
        sets["imbalance"].append(_as_task(name, Xc_i, yc_i, Xt_i, yt_i))
    return sets
