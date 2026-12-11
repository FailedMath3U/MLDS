#!/usr/bin/env bash
# Reproduce Phase 1-3 CNN + leveled 12-bit Gray GA + 3x1D BO experiments and validation suites on Deepdish.
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${A4_DATA:?Set A4_DATA to the digits dataset directory on Deepdish}"
python_bin="${A4_PYTHON:-.venv/bin/python}"
results_dir="${A4_RESULTS:-results_cnn}"
seed="${A4_SEED:-1668}"

"$python_bin" data.py prepare --data-dir "$A4_DATA" --results "$results_dir" --seed "$seed"
"$python_bin" validate.py --suite all --data-dir "$A4_DATA" --results "$results_dir" --arch cnn
"$python_bin" run.py --stage all --data-dir "$A4_DATA" --results "$results_dir" --arch cnn --seed "$seed"
"$python_bin" run.py --stage multiseed --data-dir "$A4_DATA" --results "$results_dir" --arch cnn --seeds "$seed" 2026 42
"$python_bin" run.py --stage bo --data-dir "$A4_DATA" --results "$results_dir/bo_onehot_4d" --arch cnn --bo-encoding onehot --bo-scale log2 --seed "$seed"
"$python_bin" run.py --stage bo --data-dir "$A4_DATA" --results "$results_dir/bo_scalar2d" --arch cnn --bo-encoding scalar2d --bo-scale log2 --seed "$seed"
"$python_bin" run.py --stage bo --data-dir "$A4_DATA" --results "$results_dir/bo_linear" --arch cnn --bo-encoding per_act_1d --bo-scale linear --seed "$seed"
"$python_bin" run.py --stage freeze --data-dir "$A4_DATA" --results "$results_dir"
"$python_bin" evaluate.py --manifest "$results_dir/frozen.json" --data-dir "$A4_DATA"
