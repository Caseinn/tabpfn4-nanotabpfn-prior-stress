# Door 22: Train Your Own nanoTabPFN And Stress-Test What It Learned

> Advent of TabPFN · Door 22 · December 22 · "Train Your Own nanoTabPFN"
> Entries close 12 Jan, 23:59 CET.

**TL;DR:** We train six small table-reading models from scratch on different recipes of made-up training tables, then test them on three toy tables and four real datasets. On the toy tables, a recipe that draws wavy class boundaries beats one that draws straight lines (mean accuracy 0.9400 vs 0.9208), and a bigger wave model does a little better (0.9500). On the real data, tested clean and under three kinds of stress (useless columns, noisy labels, class imbalance), the small wave model is the best all-rounder (0.7245 mean balanced accuracy). A variant trained to expect useless columns wins clearly only on the useless-column test; the variants trained for noisy labels and imbalance lose to the original. A training recipe can help in one condition and hurt in another.

## Contents
1. [Plain-Language Glossary](#plain-language-glossary)
2. [The Idea In Plain Words](#the-idea-in-plain-words)
3. [What We Tested](#what-we-tested)
4. [The Data](#the-data)
5. [From Notebook To Repo](#from-notebook-to-repo)
6. [How We Tested](#how-we-tested)
7. [Results](#results)
8. [Figures](#figures)
9. [Reproduce](#reproduce)
10. [Reproducibility Notes](#reproducibility-notes)
11. [Files](#files)
12. [License](#license)

## Plain-Language Glossary

These six terms cover most of the jargon used here.

| Term | What it means here |
|---|---|
| **Tabular data** | Spreadsheet-style data: rows are examples, columns are measurements ("features"), and one column is the answer to predict. |
| **TabPFN / nanoTabPFN** | A *tabular foundation model* predicts a column by reading a few labeled rows of the same table, without being retrained. nanoTabPFN is the tiny version from the lesson: a small transformer network that trains in seconds on a laptop GPU. |
| **Context rows** | The labeled rows the model is allowed to look at before it predicts the rest. This project uses 40 context rows. |
| **Prior** | The recipe for the made-up tables the model practices on during training. A prior decides the shape of the boundary between classes, how noisy the labels are, how many features a table has, and how common each class is. |
| **Balanced accuracy** | Accuracy computed separately for each class and then averaged (0.50 = coin-flip level). A model cannot inflate it by always guessing the majority class. |
| **Stress condition** | A controlled change to an evaluation table that mimics a real-world problem: added useless columns, flipped labels, or a rare positive class. |

## The Idea In Plain Words

A standard classifier is trained on your data before it can predict on that data. TabPFN skips that step: you hand it a few labeled example rows from your table (the *context*) and the rows you want to predict, and it predicts the new rows without training on your table. It can do this because it was pre-trained on a huge stream of synthetic tables, so it has learned how to "read" a table in context.

nanoTabPFN is the small version used in the DeepLearning.AI lesson: a small transformer (the same broad family of neural network behind modern language tools) that checks relationships between the features of a row and between the rows of each feature. It is small enough to train from scratch in under a minute on a laptop GPU.

None of that pre-training uses real spreadsheets. Before the model ever meets your data, its entire world is a **prior**, a recipe that keeps generating synthetic tables. The recipe decides, for example, whether classes split along a straight line or a wavy curve, whether labels are clean or sometimes flipped, and whether one class is rare. The model learns the habits of the tables its recipe keeps showing it.

So the prior looks like a useful setting. Training on tables with irrelevant columns, noisy labels or rare positives might prepare the model for those real tables. It might also help on one kind of mess while costing accuracy on another. This repo tests whether that trade-off shows up in practice.

### The Bet

The lesson gives three baseline runs: a small model on the lines prior, the same small model on a richer wave prior, and a larger model on the wave prior. Those runs leave one claim untested: does the prior only set the shape of the decision boundary, or can it also prepare the model for real-world failure modes?

Our bet: changing the prior should change which real tables the model handles well, because the prior is the only training data the model sees. We test one change at a time. Each variant copies `small_wave`'s architecture (48-wide embeddings, 2 layers), training budget (750 steps), seed and batch size exactly, and changes only the prior:

- `var_irrelevant`: wave prior with two extra columns that have nothing to do with the label (feature columns are shuffled per table). Hypothesis: it should cope better with real tables that contain irrelevant features.
- `var_noisy`: wave prior with label-flip noise up to 20% per table. Hypothesis: it should win on real datasets with noisy labels.
- `var_imbalance`: wave prior with the positive class held to 5% to 25% of rows. Hypothesis: it should hold up when the test set is mostly negative.

If the bet is right, `var_irrelevant` beats `small_wave` under distractors, `var_noisy` wins under label noise, and `var_imbalance` does better on imbalanced data. We also run every model through the same real-data stress suite.

The names refer to the model and the synthetic tables it trains on: "small" and "large" set the embedding width and layer count, and "lines" and "wave" describe the shape of the class boundary in those tables.

## What We Tested

| Piece | What it is | Scale |
|---|---|---|
| Trained models | Three lesson baselines: `small_lines`, `small_wave`, `large_wave`. Three variants that change one knob of `small_wave`: `var_irrelevant`, `var_noisy`, `var_imbalance`. | 6 checkpoints |
| Synthetic test tables | The lesson's three fixed toy tables: a straight line, a slow sine, and a sine with a fast wave layered on top. | 40 labeled rows + 400 test rows each |
| Real tables | Breast cancer, ionosphere, diabetes and heart-statlog, each turned into a small prediction task. | 40 labeled rows + up to 300 test rows each |
| Test conditions | Clean data, 8 extra useless columns, 10% flipped labels, ~10% minority class. | 4 datasets × 4 conditions = 16 tasks per model |
| Classic baselines | Logistic regression and random forest fit on the same 40 labeled rows of the synthetic exams. | 2 extra predictors (synthetic only) |

The synthetic tables are tiny and easy to visualize, so the effect of a prior shows up there first: a wavy boundary visibly beats a straight one. The real tables are small numeric binary datasets. Forty context rows is a hard setup for any classifier, which is why a prior that taught good habits might matter. Each model sees the same four versions of each real table: clean, with eight shuffled distractor columns added, with 10% of labels flipped, and resampled so only about 10% of the test rows belong to the minority class.

## The Data

### Synthetic Priors

All five priors share one sampler (`src/prior.py`). The first two are the lesson formulas, and they draw random numbers in the same order, so for a given seed they produce the same tables as the notebook.

| Prior | What it generates | Used by |
|---|---|---|
| `lines` | Straight boundary `x2 = a + b*x1`, plus random scatter and slight label noise. | `small_lines` |
| `wave` | Wavy boundary `x2 = a + b*x1 + A*sin(w*x1 + phi)`, plus scatter and noise. | `small_wave`, `large_wave` |
| `irrelevant_features` | Wave boundary plus 2 extra feature columns unrelated to the label; feature columns are shuffled per table. | `var_irrelevant` |
| `noisy_labels` | Wave boundary plus a per-table label-flip probability drawn between 0 and 20%. | `var_noisy` |
| `class_imbalance` | Wave boundary shifted so positives make up 5% to 25% of the table. | `var_imbalance` |

The two baseline priors keep the lesson's settings: intercept and slope drawn from a normal distribution, wave amplitude uniform on 0 to 2, frequency uniform on 0.5 to 5, phase uniform over a full turn, scatter noise size `noise_std=0.1`, and 50 rows per table.

### Synthetic Test Sets

| Test set | True boundary | Rows |
|---|---|---:|
| `line` | `x2 = 0.2 + x1` | 40 context + 400 test |
| `slow_sine` | `x2 = 1.2*sin(x1)` | 40 context + 400 test |
| `sine_fast_wave` | `x2 = sin(x1) + 0.5*sin(3.5*x1)` | 40 context + 400 test |

Generated once from base seed 1234 (the three sets use seeds 1234, 1235 and 1236) with boundary noise 0.1. They are never used for training. The classic baselines are scikit-learn `LogisticRegression(max_iter=1000)` and `RandomForestClassifier(n_estimators=100, random_state=42)`, both fit on the same 40 labeled context rows.

### Real Datasets And Stress Conditions

| Dataset | Rows | Features | Positive share | Source |
|---|---:|---:|---:|---|
| `breast_cancer` | 569 | 30 | 0.63 | scikit-learn bundled |
| `ionosphere` | 351 | 34 | 0.64 | OpenML (`ionosphere`, class) |
| `diabetes` | 768 | 8 | 0.35 | OpenML (`diabetes`, class) |
| `heart_statlog` | 270 | 13 | 0.44 | OpenML (`heart-statlog`, class) |

*Positive share* is the fraction of rows in the positive (class 1) class, after cleaning. Each dataset gets one fixed 40-row labeled context, drawn so it keeps the dataset's original class mix (a stratified split), and up to 300 held-out test rows.

The clean, distractors and label-noise conditions all start from that same base split. The imbalance condition is resampled from the full dataset, so the class mix can be controlled.

| Condition | What changes |
|---|---|
| `clean` | Rows exactly as they come. |
| `distractors` | 8 extra columns copied from real columns and shuffled across rows, destroying their link to the label. |
| `label_noise` | Each context and test label flipped independently with probability 0.10. |
| `imbalance` | Context and test rows resampled to roughly a 10% minority class. |

<details>
<summary>Dataset provenance and exact splits</summary>

- The three OpenML datasets are fetched with `fetch_openml(name, version=1, as_frame=True, parser="auto")` and cached as CSV under `data/` (gitignored). `breast_cancer` comes from `sklearn.datasets.load_breast_cancer(as_frame=True)`.
- The loader keeps only numeric feature columns and drops rows with missing values. The target is binary; for OpenML data, the loader maps the lexicographically last class to 1.
- Base split seed is `42 + dataset_index` (order: breast_cancer, ionosphere, diabetes, heart_statlog), with `seed + 1` used to pick the test subset when more than 300 rows remain after the context. Distractor columns and label flips use `numpy.random.default_rng(42 + dataset_index)`; imbalance resampling uses `numpy.random.default_rng(142 + dataset_index)`.
- Every model sees the same splits. The real-data comparison scores nanoTabPFN runs only; we do not refit logistic regression or random forest on these datasets.

</details>

## From Notebook To Repo

The code is adapted from the DeepLearning.AI lesson [How are Tabular Foundation Models built?](https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents/lesson/dep1n9/how-are-tabular-foundation-models-built%3F). Moving it into a repo and adding the experiment changed these pieces:

- Prior (`src/prior.py`): both lesson priors keep their formulas and draw order. Each prior is one `PriorSpec` and all five share `_sample_with_spec`. The three variants each change one setting: distractor count, maximum label-flip rate, or positive-share range.
- Model (`src/model.py`): `TransformerLayer` and `NanoTabPFN` are copied as-is. `load_model` rebuilds a model from a saved checkpoint.
- Training (`src/train.py`): the loop matches the lesson: AdamW optimizer with a cosine learning-rate schedule, 32 tables per step, cross-entropy loss on the unlabeled rows, and the GPU when available. The logging interval `num_steps // 10` is guarded with `max(1, ...)` so a smoke test shorter than 10 steps cannot divide by zero.
- Evaluation (`src/evaluate.py`): the lesson's `helper.py` was missing from the download, so we reconstructed its evaluation functions from the lesson description. We added `score_real_sets` to compute accuracy and balanced accuracy on the real stress suite. `predict_proba` moves inputs to the model's device so CPU-loaded checkpoints and GPU-trained models both work.
- Real data (`src/real_data.py`): caches the four real datasets, builds the fixed context/test split and the four stress conditions.
- Plotting (`src/plotting.py`): rebuilt in the `figures4papers` house style: compact 15 pt panels for prior samples and prediction maps, 24 pt bars with annotated values and dedicated legend panels for comparisons, semantic blue/green/red/neutral palette, hidden top/right spines, frameless legends, 300 dpi PNG + PDF export.
- Scripts: `train_runs.py` trains registered runs and writes `results/metrics.csv`; `eval_real.py` writes `results/metrics_real.csv`; `make_figures.py` renders every figure; `download_data.py` fills the real-dataset cache.

## How We Tested

| Run | Group | Prior | Emb | Layers | Steps | Compared against | Train time (s) |
|---|---|---|---:|---:|---:|---|---:|
| `small_lines` | baseline | lines | 48 | 2 | 750 | n/a | 16.2 |
| `small_wave` | baseline | wave | 48 | 2 | 750 | n/a | 5.3 |
| `large_wave` | baseline | wave | 96 | 3 | 2,500 | n/a | 27.2 |
| `var_irrelevant` | variant | irrelevant_features | 48 | 2 | 750 | `small_wave` | 6.8 |
| `var_noisy` | variant | noisy_labels | 48 | 2 | 750 | `small_wave` | 6.7 |
| `var_imbalance` | variant | class_imbalance | 48 | 2 | 750 | `small_wave` | 6.2 |

*Emb* is the width of the model's internal number vectors; *layers* is how many transformer blocks it has. Together they set the model's size.

- Every run sets `torch.manual_seed(42)` before creating and training the model.
- Pre-training uses the lesson settings: 32 tables per step, peak learning rate `1e-3` with cosine decay, `noise_std=0.1`.
- These runs trained and evaluated on an NVIDIA GeForce RTX 5060 Laptop GPU with `torch 2.14.1+cu130`. The total pre-training time was about 68 s. `small_lines` ran first and included the first-run CUDA warmup, so its time is not comparable to the other 750-step runs.
- The training loops never see the synthetic test sets, and all models share the fixed real-data splits and stress conditions.
- The main metric is test accuracy on synthetic data and balanced accuracy on real data: the imbalance condition is deliberately skewed, and plain accuracy would reward ignoring the minority class.

<details>
<summary>Full experimental protocol</summary>

- Each checkpoint stores the run metadata, state dict, training time and per-dataset accuracies. `train_runs.py` rewrites the rows for the models it retrains (and the two scikit-learn baselines) in `results/metrics.csv` and keeps the other trained model rows intact, so one run can be retrained without losing the rest of the table.
- The synthetic comparison uses the same 40 context rows of each of the three test datasets, then reshapes the scores into a long table with a `mean` row per model.
- Real evaluation (`scripts/eval_real.py`) loops over every available checkpoint and all 16 tasks (4 datasets × 4 conditions), writing one row per model, condition and dataset with `accuracy` and `balanced_accuracy`.
- `make_figures.py` regenerates prior samples for lines, wave, noisy labels and class imbalance; prediction maps for runs whose prior has 2 features (`var_irrelevant` has 4 features and is skipped with a note); the synthetic accuracy comparison; and the real-data comparison from `results/metrics_real.csv`.
- Training times are wall-clock seconds from `time.perf_counter()` and vary slightly between runs and hardware. Accuracy is deterministic given a seed on matched hardware, but cross-hardware reruns may differ in the last decimal.
- We did not choose any model by looking at the test sets; the variants were fixed before evaluation. The real-data suite is a diagnostic, not a hyperparameter search.

</details>

## Results

### Synthetic Accuracy

Test accuracy on the three lesson datasets, plus the mean. Values come from `results/metrics.csv`. Higher is better; 1.000 would be perfect.

| Model | Line | Slow sine | Sine + fast wave | Mean | Train (s) |
|---|---:|---:|---:|---:|---:|
| `small_lines` (lines prior) | 0.9650 | 0.9425 | 0.8550 | 0.9208 | 16.2 |
| `small_wave` (wave prior) | 0.9625 | 0.9550 | 0.9025 | 0.9400 | 5.3 |
| **`large_wave` (wave prior, larger)** | 0.9650 | **0.9725** | **0.9125** | **0.9500** | 27.2 |
| `var_irrelevant` (irrelevant features) | 0.9375 | 0.9425 | 0.8750 | 0.9183 | 6.8 |
| `var_noisy` (noisy labels) | 0.9500 | 0.9650 | 0.8850 | 0.9333 | 6.7 |
| `var_imbalance` (class imbalance) | 0.8775 | 0.8850 | 0.8050 | 0.8558 | 6.2 |
| Logistic regression | **0.9700** | 0.8700 | 0.8300 | 0.8900 | n/a |
| Random forest | 0.8475 | 0.8400 | 0.8325 | 0.8400 | n/a |

![Accuracy comparison per dataset](figures/accuracy_comparison.png)

- `small_lines` and `small_wave` have the same architecture, steps and seed. Swapping the lines prior for the wave prior lifts the fast-wave set from 0.8550 to 0.9025 and the mean from 0.9208 to 0.9400. On the straight line they tie (0.9650 vs 0.9625). Logistic regression edges both there at 0.9700, then falls behind on the curves.
- The larger wave model does a little better: moving from 48-wide/2-layer/750-step to 96-wide/3-layer/2,500-step lifts the slow sine from 0.9550 to 0.9725 and the fast wave from 0.9025 to 0.9125, for a mean of 0.9500.
- Each variant scores lower on the toy exams than `small_wave` (0.9400): 0.9183, 0.9333 and 0.8558. The class-imbalance variant suffers most because its synthetic training tables are mostly negative while the toy tests are balanced. `var_noisy` only improves the slow sine (0.9650 vs 0.9550) and loses on the other two.
- Random forest struggles with only 40 labeled rows. With so few examples, trees cannot carve the boundary; mean accuracy 0.8400.

### Real-Data Balanced Accuracy

Mean **balanced accuracy** over the four real datasets, per condition (0.500 = coin flip). "Overall" is the mean over all 16 tasks. Values come from `results/metrics_real.csv`. Plain accuracy gives the same ranking; `small_wave` scores 0.7396.

| Model | Clean | Distractors | Label noise | Imbalance | Overall |
|---|---:|---:|---:|---:|---:|
| **`small_wave`** | **0.7543** | 0.7053 | 0.6816 | **0.7570** | **0.7245** |
| `var_irrelevant` | 0.7500 | **0.7250** | 0.6831 | 0.6430 | 0.7003 |
| `large_wave` | 0.7001 | 0.6630 | 0.6312 | 0.7490 | 0.6858 |
| `var_noisy` | 0.7110 | 0.6418 | 0.6582 | 0.6558 | 0.6667 |
| `small_lines` | 0.6433 | 0.5874 | 0.6000 | 0.6638 | 0.6237 |
| `var_imbalance` | 0.6734 | 0.5653 | 0.5984 | 0.5551 | 0.5980 |

![Balanced accuracy on four real datasets](figures/real_accuracy_comparison.png)

- `large_wave` tops the synthetic table at 0.9500 but drops to 0.6858 on real data, while `small_wave` holds 0.7245. More size and more steps on the synthetic recipe did not transfer to these small real tables.
- `var_irrelevant` beats `small_wave` under distractors (0.7250 vs 0.7053) and is essentially tied on clean (0.7500 vs 0.7543) and label-noise data (0.6831 vs 0.6816). It pays for that on the imbalance condition, where it drops to 0.6430.
- `var_noisy` trails `small_wave` under label noise (0.6582 vs 0.6816) and on every other condition. `var_imbalance`, trained on mostly negative tables, is the weakest model on the imbalance condition (0.5551 vs 0.7570) and near the bottom elsewhere; only on clean data does it edge `small_lines` (0.6734 vs 0.6433).
- On the real data, `small_lines` is the weakest of the three lesson baselines (0.6237) and the wave prior is strongest (`small_wave` 0.7245; `large_wave` 0.6858). With only 40 context rows, the shape of the training boundary still matters more than the stress-specific extras.
- These scores rest on small samples: four datasets, one split each, 40 labeled rows and up to 300 test rows per task. Differences of a few thousandths are noise, and gaps of a couple of hundredths are fragile. The clearer gaps are `small_wave` at 0.7245 versus `var_noisy` (0.6667), `small_lines` (0.6237) and `var_imbalance` (0.5980); the gaps to `var_irrelevant` (0.7003; 0.02) and `large_wave` (0.6858; 0.04) are small enough that a rerun could reorder them.

### What The Results Mean

Across both tables, the prior shapes what the model learns. On the synthetic tests, waves beat lines on curved data, a larger wave model helps, and a model trained on imbalanced tables behaves differently on balanced tests. On real data, each targeted prior helped at most its own target condition: `var_irrelevant` beat `small_wave` on distractors, while `var_noisy` and `var_imbalance` lost on theirs. `small_wave` had the highest average score across the real conditions.

A follow-up experiment could mix priors (lines + wave + distractors + noise + imbalance) instead of swapping one for another, try a range of strengths for each setting, and evaluate on more real tables so the ranking has error bars worth trusting.

## Figures

Every figure in this README is generated by `scripts/make_figures.py`.

| Prior samples (lines) | Prior samples (wave) |
|---|---|
| ![lines prior samples](figures/prior_samples_lines.png) | ![wave prior samples](figures/prior_samples_wave.png) |

Prediction maps for the five runs with a 2D prior are in `figures/` as PNG and PDF: `predictions_small_lines`, `predictions_small_wave`, `predictions_large_wave`, `predictions_var_noisy` and `predictions_var_imbalance`. The `var_irrelevant` run has four feature columns, two real and two distractors, so its decision surface cannot be drawn on two axes; `make_figures.py` skips it with a note. Prior samples for the noisy-label and class-imbalance priors are also in `figures/` (`prior_samples_noisy_labels`, `prior_samples_class_imbalance`).

## Reproduce

```powershell
uv sync

# quick smoke test: 20 steps, writes results/smoke.csv and checkpoints/smoke/
uv run python -m scripts.train_runs --runs small_lines --steps 20 --output results/smoke.csv --checkpoint-dir checkpoints/smoke

# everything: cache real data, train six runs, evaluate real stress suite, render figures
make all

# or run the four steps by hand
uv run python -m scripts.download_data
uv run python -m scripts.train_runs
uv run python -m scripts.eval_real
uv run python -m scripts.make_figures
```

`make data`, `make train`, `make eval-real`, `make figures` and `make smoke` wrap the same commands. If you do not have `make` (common on plain Windows), run the `uv run ...` lines directly.

What each step produces:

- `scripts.download_data` writes cached CSVs in `data/` (gitignored; downloaded on first run).
- `scripts.train_runs` writes `checkpoints/{run}.pt` and `results/metrics.csv`.
- `scripts.eval_real` writes `results/metrics_real.csv`.
- `scripts.make_figures` writes PNG + PDF files in `figures/`.

`uv sync` installs the CUDA build of PyTorch configured in `pyproject.toml` (CUDA 13.0 wheel index). The code runs on the GPU when one is available and falls back to the CPU otherwise. On a CPU-only machine, training works but is slower; switch to a CPU PyTorch wheel if you want a smaller install.

## Reproducibility Notes

- `helper.py` was not in the notebook download, so we reconstructed the evaluation functions from the lesson text. The model, lesson priors and training loop follow the notebook; the two baseline priors share one sampler that reproduces the notebook's random-draw order bit-for-bit.
- Results in this README come from one GPU run on an RTX 5060 Laptop (`torch 2.14.1+cu130`). An earlier CPU run gave slightly different last-decimal numbers (for example, `large_wave` mean 0.9525 instead of 0.9500). Rerun the pipeline on your hardware if you need the exact table; the ordering of the results is stable.
- `small_lines` vs `small_wave` compares priors at equal budget; `small_wave` vs `large_wave` compares model sizes on the wave prior; each variant changes one setting relative to `small_wave`. No comparison isolates every factor at once. That is deliberate: the baselines come from the lesson, and the variants are single-change probes.
- Real-data balanced accuracy is averaged over only four datasets, so the error bars on the real comparison chart are standard deviations across four numbers. Treat them as a warning, not a confidence interval.
- The OpenML datasets are cached under `data/` on first run; `data/` is gitignored. The split and stress-condition seeds are fixed in `src/real_data.py`.

## Files

```text
door-22/
  pyproject.toml, uv.lock, Makefile, README.md, .gitignore, LICENSE
  src/config.py        # paths, seed, Run definition, baseline + variant runs
  src/prior.py         # lines + wave lesson priors, 3 stress variants, shared sampler
  src/model.py         # TransformerLayer + NanoTabPFN, unchanged; checkpoint loader
  src/train.py         # pre-training loop, unchanged apart from prior switch
  src/evaluate.py      # reconstructed helper.py: synthetic + real scoring, baselines
  src/real_data.py     # four real datasets, fixed splits, four stress conditions
  src/plotting.py      # figures4papers-style prior, prediction and comparison figures
  scripts/download_data.py   # cache the real datasets under data/
  scripts/train_runs.py      # train registered runs, save checkpoints, metrics.csv
  scripts/eval_real.py       # score checkpoints on the real stress suite -> metrics_real.csv
  scripts/make_figures.py    # regenerate all figures from checkpoints and metrics
  checkpoints/{run}.pt        # trained weights + metadata
  results/metrics.csv         # synthetic accuracy per (model, dataset), train seconds
  results/metrics_real.csv    # real accuracy/balanced accuracy per (model, condition, dataset)
  figures/                    # prior samples, prediction maps, comparison charts (PNG + PDF)
  data/                       # cached real datasets (created on first run, gitignored)
```

## License

MIT License, copyright (c) 2026 Dito Rifki Irawan. See [LICENSE](LICENSE) for the full text.
