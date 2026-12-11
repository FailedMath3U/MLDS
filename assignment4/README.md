# MLDS Assignment 4 — AutoML (Genetic Algorithm & Bayesian Optimization)

Hyperparameter optimization of mini-batch size $B \in [16, 1024]$ and activation $\alpha \in \{\text{RELU}, \text{sigmoid}, \text{tanh}\}$ for SGD-trained digit classification on the Federated EMNIST digits subset (10 classes).

| Method | Architecture | Selected $(B^*, \alpha^*)$ | Val Macro-F1 | Held-Out Test Accuracy | Test Macro-F1 |
| --- | --- | --- | ---: | ---: | ---: |
| GA (12-bit Gray $\log_2 B$) | `DigitResCNN` (`cnn`) | `(78, RELU)` | 0.998454 | 99.90% (1,048/1,049) | 0.998916 |
| BO ($3 \times 1$D Matérn-5/2 GPs) | `DigitResCNN` (`cnn`) | `(78, RELU)` | 0.998454 | 99.90% (1,048/1,049) | 0.998916 |
| BO ($4$D 1-Hot ablation) | `DigitResCNN` (`cnn`) | `(28, sigmoid)` | 0.997314 | --- | --- |
| BO (Scalar 2D ablation) | `DigitResCNN` (`cnn`) | `(41, sigmoid)` | 0.996310 | --- | --- |
| BO ($3 \times 1$D Linear $B$ ablation) | `DigitResCNN` (`cnn`) | `(50, RELU)` | 0.997353 | --- | --- |
| Legacy GA baseline | `mlp` | `(61, tanh)` | 0.927676 | 93.33% (979/1,049) | 0.933492 |
| Legacy BO baseline | `mlp` | `(28, tanh)` | 0.943215 | 94.18% (988/1,049) | 0.941549 |

The recorded validation suites (`28/28` checks), search histories, multi-seed stability traces (`seeds = 1668, 2026, 42`), BO ablations, and frozen test metrics are stored in [results_cnn](results_cnn/) (legacy MLP baseline traces are in [results](results/)).

## Files

- `data.py`: Loads `train_X.npy`/`train_y.npy`/`test_X.npy`/`test_y.npy` (or extracts digits `< 10` from `train_data.npy`/`test_data.npy`) and creates a deterministic stratified 80/20 split without touching test data.
- `metrics.py`: Vectorized macro-averaged F1 score and confusion-matrix metrics with zero-support guards.
- `model.py`: Deterministic neural network builders (`DigitResCNN` `cnn` with activation-aware Kaiming/Xavier initialization, plus legacy `mlp`).
- `trainer.py`: Preloaded device SGD mini-batch trainer (`label_smoothing=0.05` training objective, unsmoothed evaluation loss, pre-norm `padding_mode='border'` affine augmentation, `min_epochs=12` warmup validation-F1 stopping, and versioned SQLite cache `eval_cache.db`).
- `ga.py`: Pure Python/NumPy 12-bit binary GA (`10`-bit Gray-coded $\log_2 B \in [4, 10]$, uniform `11` activation repair, linear-scaled roulette selection with $P_i=1/N$ fallback, one-point crossover, bit-flip mutation, and age-based eviction).
- `bo.py`: `bayesian-optimization` (`bayes_opt`) GP-UCB optimizer supporting `3x1d` (`per_act_1d`), `onehot` (4D), and `scalar2d` encodings on `log2` or `linear` batch scales.
- `run.py`: Orchestrates GA, BO, full-development retraining, multi-seed comparison vs. random search (`AUBC@30`), and checkpoint freezing.
- `validate.py`: Automated parity guards (`sklearn` / PyTorch / NumPy) and algorithmic control suites (`metrics`, `ga`, `bo`, `ml`).
- `evaluate.py`: Frozen-checkpoint evaluator for held-out `test_X.npy`/`test_y.npy` (or `test_data.npy`).
- `plot.py`: Regenerates all standard and non-standard figures from recorded JSON traces.
- `deepdish_cnn.sh` / `deepdish.sh`: End-to-end Deepdish runners (CNN primary pipeline vs. legacy MLP baseline).

## Run computation on Deepdish

From a local terminal with SSH access:

```sh
: "${DEEPDISH_HOST:?Set DEEPDISH_HOST to your SSH user and hostname}"
ssh "$DEEPDISH_HOST" 'mkdir -p ~/mlds_assignment4_compute/data'
scp data.py metrics.py model.py trainer.py ga.py bo.py run.py validate.py evaluate.py \
  deepdish_cnn.sh requirements-compute.txt "$DEEPDISH_HOST:mlds_assignment4_compute/"
scp ~/Downloads/Assignment3-data/{train_data.npy,test_data.npy} "$DEEPDISH_HOST:mlds_assignment4_compute/data/"
ssh "$DEEPDISH_HOST"
```

On Deepdish inside your Python 3.12 environment:

```sh
cd ~/mlds_assignment4_compute
python -m pip install -r requirements-compute.txt
export A4_DATA="$PWD/data"
CUDA_VISIBLE_DEVICES=3 bash deepdish_cnn.sh
```

| Command | Evidence |
| --- | --- |
| `python3 data.py prepare --data-dir /path/to/data --results results_cnn` | Deterministic stratified split manifest and SHA-256 fingerprint (`split.json`). |
| `python3 validate.py --suite metrics --data-dir /path/to/data --results results_cnn` | Macro-F1 parity vs. `sklearn` and PyTorch/NumPy zero-support guards. |
| `python3 validate.py --suite ga --results results_cnn` | Gray-coded $\log_2 B$ transitions, uniform `11` repair, roulette scaling/fallback, age steps, and synthetic convergence. |
| `python3 validate.py --suite bo --results results_cnn` | Planted multimodal optimum recovery, $3\times 1$D vs. $4$D collapse diagnostics, and ordinal `scalar2d` leak checks. |
| `python3 validate.py --suite ml --data-dir /path/to/data --results results_cnn --arch cnn` | Train-only normalization, `border` padding corners, tail merging, label-permutation control, warmup rescue, and epoch-budget shift. |
| `python3 run.py --stage ga --data-dir /path/to/data --results results_cnn --seed 1668` | Leveled GA search (`ga_history.json`) and 100% dev retraining (`ga_retrain.json`). |
| `python3 run.py --stage bo --data-dir /path/to/data --results results_cnn --seed 1668` | $3\times 1$D BO search (`bo_history.json`) and 100% dev retraining (`bo_retrain.json`). |
| `python3 run.py --stage multiseed --data-dir /path/to/data --results results_cnn --seeds 1668 2026 42` | Three-seed GA/BO/Random anytime sample-efficiency comparison (`multiseed.json`). |
| `python3 run.py --stage freeze --data-dir /path/to/data --results results_cnn` | Validation-selected checkpoint SHA-256 manifest (`frozen.json`). |
| `python3 evaluate.py --manifest results_cnn/frozen.json --data-dir /path/to/data` | Held-out test evaluation (`test.csv`, `test_summary.json`). |

## Regenerate figures locally

Render all PNG and PDF figures locally from the tracked JSON results:

```sh
python3 -m pip install -r requirements-report.txt
python3 plot.py --results results_cnn --out figures_cnn
```
