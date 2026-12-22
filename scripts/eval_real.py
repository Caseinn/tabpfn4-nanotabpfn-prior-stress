"""Score saved checkpoints on the real datasets and their stress conditions."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import config, real_data
from src.evaluate import score_real_sets
from src.model import load_model

CSV_COLUMNS = ["model", "group", "reference", "condition", "dataset",
               "accuracy", "balanced_accuracy"]


def main() -> None:
    """Evaluate every available checkpoint on the fixed real-data splits."""
    parser = argparse.ArgumentParser(description="Evaluate door-22 runs on real datasets.")
    parser.add_argument("--runs", default=",".join(config.RUNS))
    parser.add_argument("--checkpoint-dir", default=str(config.CHECKPOINTS_DIR))
    parser.add_argument("--output", default=str(config.METRICS_REAL_PATH))
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    run_names = [name.strip() for name in args.runs.split(",") if name.strip()]
    sets = real_data.build_real_sets()

    rows = []
    for run_name in run_names:
        checkpoint_path = checkpoint_dir / f"{run_name}.pt"
        if not checkpoint_path.exists():
            print(f"skip {run_name}: missing {checkpoint_path}")
            continue
        _, model = load_model(checkpoint_path)
        run = config.RUNS.get(run_name)
        for scores in score_real_sets(model, sets):
            rows.append({
                "model": run_name,
                "group": ("baseline" if run_name in config.BASELINE_RUNS
                          else "variant"),
                "reference": run.reference if run else None,
                **scores,
            })
        print(f"scored {run_name}")

    frame = pd.DataFrame(rows, columns=CSV_COLUMNS)
    model_order = {name: index for index, name in enumerate(config.RUNS)}
    condition_order = {name: index for index, name in enumerate(real_data.CONDITIONS)}
    dataset_order = {name: index for index, name in enumerate(real_data.REAL_DATASETS)}
    frame = frame.assign(
        _model_order=frame["model"].map(model_order),
        _condition_order=frame["condition"].map(condition_order),
        _dataset_order=frame["dataset"].map(dataset_order),
    )
    frame = frame.sort_values(
        ["_model_order", "_condition_order", "_dataset_order"]
    ).drop(columns=["_model_order", "_condition_order", "_dataset_order"])
    frame[["accuracy", "balanced_accuracy"]] = frame[
        ["accuracy", "balanced_accuracy"]
    ].round(4)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
