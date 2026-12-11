#!/usr/bin/env bash
# Reproduce Assignment 4 experiments and validation suites on Deepdish.
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${A4_DATA:?Set A4_DATA to the digits dataset directory on Deepdish}"
python_bin="${A4_PYTHON:-.venv/bin/python}"
arch="${A4_ARCH:-mlp}"
lr="${A4_LR:-0.01}"
momentum="${A4_MOMENTUM:-0.9}"
max_epochs="${A4_EPOCHS:-35}"
seed="${A4_SEED:-1668}"

"$python_bin" data.py prepare --data-dir "$A4_DATA" --results results --seed "$seed"
"$python_bin" validate.py --suite all --data-dir "$A4_DATA" --results results --arch "$arch" --lr "$lr" --momentum "$momentum"
"$python_bin" run.py --stage all --data-dir "$A4_DATA" --results results --arch "$arch" --lr "$lr" --momentum "$momentum" --max-epochs "$max_epochs" --seed "$seed"
"$python_bin" run.py --stage multiseed --data-dir "$A4_DATA" --results results --arch "$arch" --lr "$lr" --momentum "$momentum" --max-epochs "$max_epochs" --seeds "$seed" 2026 42
"$python_bin" run.py --stage freeze --data-dir "$A4_DATA" --results results
"$python_bin" evaluate.py --manifest results/frozen.json --data-dir "$A4_DATA"
