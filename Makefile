.PHONY: data smoke train eval-real figures all

data:
	uv run python -m scripts.download_data

smoke:
	uv run python -m scripts.train_runs --runs small_lines --steps 20 --output results/smoke.csv --checkpoint-dir checkpoints/smoke

train:
	uv run python -m scripts.train_runs

eval-real:
	uv run python -m scripts.eval_real

figures:
	uv run python -m scripts.make_figures

all: data train eval-real figures
