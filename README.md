# splitbleed

**Offline static AST linter that catches ML preprocessing and resampling data leakage across train/test splits in Python scripts and Jupyter notebooks.**

Zero runtime dependencies (Python 3.10+ stdlib only).

## What's novel

Most ML leakage bugs happen in ordinary, syntactically valid Python code: scaling or imputing a dataframe before `train_test_split`, running `SMOTE().fit_resample()` before cross-validation, or copy-pasting `scaler.fit_transform(X_test)` instead of `scaler.transform(X_test)`.

Unlike regex linters or runtime wrappers, `splitbleed` performs **scope-aware static AST data-flow analysis** over `.py` files and `.ipynb` notebooks:

- Tracks import aliases, stateful vs. stateless transformers (e.g. `StandardScaler` vs. row-wise `Normalizer`), resamplers (`SMOTE`, `ADASYN`, etc.), and whole-dataset aggregations (`df.mean()`, `np.std(X)`).
- Propagates dataset lineage across assignments (`df["age"] = ...` → `X = df.drop(...)` → `train_test_split(X, y)`).
- Recognizes `train_test_split`, `KFold`/`StratifiedKFold` loops, `cross_val_score`/`GridSearchCV`, PyTorch `random_split`, and manual slice splits (`X[:n]`, `X[n:]`).
- Avoids false positives on `sklearn.pipeline.Pipeline` inside CV, row-wise `axis=1` aggregations, exploratory `print(df.mean())` calls, and stateless transforms.
- Maps Jupyter notebook findings back to exact **(cell, line)** coordinates while safely ignoring IPython magics (`%matplotlib`, `!pip`).

## Rules

| Rule | Severity | What it catches |
| --- | --- | --- |
| `fit-before-split` | `high` | Stateful transformer (`StandardScaler`, `TfidfVectorizer`, `PCA`, `SimpleImputer`, `TargetEncoder`, etc.) fitted on full dataset before `train_test_split`, `random_split`, or manual slice split. |
| `fit-before-cv` | `high` | Stateful transformer fitted on full dataset before `cross_val_score`, `cross_validate`, `GridSearchCV.fit`, or `KFold.split` instead of inside a `Pipeline`. |
| `resample-before-split` | `high` | Resampler (`SMOTE`, `ADASYN`, `RandomOverSampler`, etc.) applied via `.fit_resample()` before splitting or CV, leaking synthetic/duplicated samples into validation/test sets. |
| `global-agg-before-split` | `medium` | Whole-dataset statistics (`.mean()`, `.median()`, `.std()`, `np.mean()`, etc.) used to impute or normalize a dataset before splitting. |
| `fit-on-test` | `high` | Calling `.fit()`, `.fit_transform()`, or `.fit_resample()` on a test or validation split (including refitting the same transformer instance already fitted on train). |

## Install

```bash
git clone https://github.com/rashedhasan090/splitbleed.git
cd splitbleed
pip install -e .
```

Or run directly with no installation:

```bash
python3 -m splitbleed path/to/project
```

## Usage

```bash
# Scan a file, notebook, or directory
splitbleed examples/leaky_pipeline.py
splitbleed notebooks/experiment.ipynb
splitbleed src/

# JSON or Markdown output for CI
splitbleed src/ --format json --fail-on high
splitbleed src/ --format markdown --fail-on medium

# Ignore specific rules
splitbleed src/ --ignore global-agg-before-split
```

Inline suppression is also supported:

```python
X_s = StandardScaler().fit_transform(X)  # splitbleed: ignore[fit-before-split]
```

## Demo

```text
$ python3 -m splitbleed examples/leaky_pipeline.py
examples/leaky_pipeline.py:21: [HIGH] fit-before-split: Dataset 'X_scaled' was fitted/transformed with StandardScaler.fit_transform on line 19 before train_test_split() on line 21, leaking test/fold statistics into training.
  fix: Call train_test_split() first, then .fit_transform() on X_train and .transform() on X_test.
examples/leaky_pipeline.py:21: [MEDIUM] global-agg-before-split: Dataset 'X_scaled' uses whole-dataset statistic df.mean() (line 13) before train_test_split() on line 21, leaking test-set distribution info.
  fix: Compute imputation/scaling statistics only on the training split and apply them to test/validation.
examples/leaky_pipeline.py:26: [HIGH] fit-on-test: Refitting 'pca' (PCA) via .fit_transform() on test/val split 'X_test' (already fitted on training data on line 25).
  fix: Use pca.transform(X_test) instead of .fit_transform().
examples/leaky_pipeline.py:33: [HIGH] resample-before-split: Dataset 'X_res' was resampled via SMOTE.fit_resample on line 32 before cross_val_score() on line 33; synthetic/duplicated samples leak across train and validation/test splits.
  fix: Split into train/test first, or wrap the resampler inside an imblearn Pipeline during cross-validation.

splitbleed: 4 finding(s) across 1 file(s).

$ python3 -m splitbleed examples/clean_pipeline.py
splitbleed: 0 findings across 1 file(s).
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT
