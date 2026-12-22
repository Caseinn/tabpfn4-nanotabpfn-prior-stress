"""Pretrain registered nanoTabPFN runs and score them on the synthetic test sets."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from src import config
from src.evaluate import (
    DATASET_NAMES, accuracy_per_dataset, compare_with_baseline, make_test_datasets,
)
from src.model import NanoTabPFN
from src.prior import num_features
from src.train import train

BASELINE_SLUGS = {"logistic regression": "logistic_regression",
                  "random forest": "random_forest"}
CSV_COLUMNS = ["model", "group", "prior", "emb", "layers", "steps", "reference",
               "dataset", "accuracy", "train_seconds"]


def main() -> None:
    """Train selected runs, save checkpoints, upsert synthetic metrics rows."""
    parser = argparse.ArgumentParser(description="Train registered nanoTabPFN runs.")
    parser.add_argument("--runs", default=",".join(config.RUNS))
    parser.add_argument("--steps", type=int, default=None,
                        help="override pretraining steps for every run (smoke tests)")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--output", default=str(config.METRICS_PATH))
    parser.add_argument("--checkpoint-dir", default=str(config.CHECKPOINTS_DIR))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    checkpoint_dir = Path(args.checkpoint_dir)
    run_names = [name.strip() for name in args.runs.split(",") if name.strip()]
    unknown = [name for name in run_names if name not in config.RUNS]
    if unknown:
        parser.error(f"unknown runs: {unknown}; choose from {sorted(config.RUNS)}")

    existing = pd.read_csv(output) if output.exists() else pd.DataFrame(columns=CSV_COLUMNS)
    written_models = set(existing["model"]) if args.skip_existing else set()

    datasets = make_test_datasets()
    trained, timings, steps_used = {}, {}, {}

    for run_name in run_names:
        run = config.RUNS[run_name]
        steps = args.steps or run.steps
        checkpoint_path = checkpoint_dir / f"{run_name}.pt"
        if args.skip_existing and run_name in written_models and checkpoint_path.exists():
            print(f"skip {run_name}: already in {output}")
            continue

        torch.manual_seed(args.seed)
        model = NanoTabPFN(emb=run.emb, layers=run.layers, heads=run.heads)
        t0 = time.perf_counter()
        model = train(model, steps, run.lr, batch_size=run.batch_size, prior=run.prior)
        elapsed = time.perf_counter() - t0
        accuracies = accuracy_per_dataset(model, datasets)

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "run": run_name, "prior": run.prior, "emb": run.emb,
                "layers": run.layers, "heads": run.heads, "steps": steps,
                "lr": run.lr, "seed": args.seed, "reference": run.reference,
                "n_features": num_features(run.prior),
                "state_dict": model.state_dict(),
                "train_seconds": elapsed, "accuracies": accuracies,
            },
            checkpoint_path,
        )
        print(f"saved {checkpoint_path} | {elapsed:.1f}s | "
              f"mean accuracy {sum(accuracies.values()) / len(accuracies):.3f}")

        trained[run_name] = model
        timings[run_name] = elapsed
        steps_used[run_name] = steps

    if not trained:
        print("nothing to train")
        return

    comparison = compare_with_baseline(trained, datasets)
    comparison["model"] = comparison["model"].replace(BASELINE_SLUGS)
    long = comparison.melt(id_vars="model", var_name="dataset", value_name="accuracy")

    meta_rows = []
    for label in comparison["model"]:
        if label in trained:
            run = config.RUNS[label]
            meta_rows.append({
                "model": label,
                "group": "baseline" if label in config.BASELINE_RUNS else "variant",
                "prior": run.prior, "emb": run.emb, "layers": run.layers,
                "steps": steps_used[label], "reference": run.reference,
                "train_seconds": round(timings[label], 2),
            })
        else:
            meta_rows.append({
                "model": label, "group": "sklearn", "prior": None, "emb": None,
                "layers": None, "steps": None, "reference": None,
                "train_seconds": None,
            })
    new_rows = long.merge(pd.DataFrame(meta_rows).drop_duplicates("model"), on="model")
    new_rows = new_rows[CSV_COLUMNS]
    for column in ("emb", "layers", "steps"):
        new_rows[column] = new_rows[column].astype("Int64")
    new_rows["accuracy"] = new_rows["accuracy"].round(4)

    if existing.empty:
        merged = new_rows
    else:
        keep = existing[~existing["model"].isin(set(new_rows["model"]))]
        merged = new_rows if keep.empty else pd.concat([keep, new_rows], ignore_index=True)
    model_order = {name: index for index, name in enumerate(
        [*config.RUNS, *BASELINE_SLUGS.values()])}
    dataset_order = {name: index for index, name in enumerate((*DATASET_NAMES, "mean"))}
    merged = merged.assign(_model_order=merged["model"].map(model_order),
                           _dataset_order=merged["dataset"].map(dataset_order))
    merged = merged.sort_values(["_model_order", "_dataset_order"]).drop(
        columns=["_model_order", "_dataset_order"])
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
