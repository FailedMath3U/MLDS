#!/usr/bin/env bash
# Run this script in the remote copy of assignment3.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${A3_DATA:?Set A3_DATA to the extracted Canvas data directory on Deepdish}"
python_bin=${A3_PYTHON:-python}
rounds=${A3_ROUNDS:-50}
slots=${A3_RAY_SLOTS:-4}
if [[ "$#" -eq 0 ]]; then
  set -- 1668
fi
seeds=()
for seed do
  seeds+=(--seed "$seed")
done
"$python_bin" data.py prepare
"$python_bin" validate.py --suite fedavg
"$python_bin" run.py --study clean-grid --rounds "$rounds" --stop-after 10 "${seeds[@]}"
"$python_bin" run.py --study clean-grid --rounds "$rounds" "${seeds[@]}"
"$python_bin" validate.py --suite laplace
"$python_bin" run.py --study noise-grid --rounds "$rounds" "${seeds[@]}"
"$python_bin" validate.py --suite writer-transfer --rounds "$rounds" "${seeds[@]}"
"$python_bin" validate.py --suite ray
"$python_bin" run.py --study ray-four --rounds "$rounds" --slots "$slots" "${seeds[@]}"
"$python_bin" run.py --freeze-selection --rounds "$rounds" "${seeds[@]}"
"$python_bin" evaluate.py
