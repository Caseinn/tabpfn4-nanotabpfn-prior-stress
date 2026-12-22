"""Cache the real binary datasets under data/ and print their shapes."""
from __future__ import annotations

from src.real_data import REAL_DATASETS, ensure_real_datasets


def main() -> None:
    """Download any missing dataset and print one summary line each."""
    frames = ensure_real_datasets()
    for name in REAL_DATASETS:
        frame = frames[name]
        print(f"{name:14} rows={len(frame):4d} features={frame.shape[1] - 1:2d} "
              f"positive={frame['target'].mean():.2f}")


if __name__ == "__main__":
    main()
