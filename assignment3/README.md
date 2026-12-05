# MLDS Assignment 3

Serial FedAvg, four-client Ray Core FedAvg, and fixed pixelwise Laplace perturbations on the Canvas Federated EMNIST dataset. The reported run used **seed 1668 and 100 communication rounds**.

| Model | Validation accuracy | Held-out test accuracy |
| --- | ---: | ---: |
| Serial FedAvg, 10 clients, 5 local epochs | 54.49% | 56.20% (2,035/3,621) |
| Ray FedAvg, 4 clients, 5 local epochs | 52.07% | 53.27% (1,929/3,621) |
| Serial FedAvg at the selected Laplace scale of 0.30 | 54.25% | 55.87% (2,023/3,621) |

The recorded histories, correctness checks, and model-selection and evaluation results are in [results_100](results_100/). Model selection used validation accuracy. The held-out test scores were computed afterward.

## Run computation on Deepdish

Use a new directory in your own Deepdish home. From a Mac Terminal with SSH access, run the following from this directory. Use the course's existing Python 3.12 environment if available, or create a separate virtual environment on Deepdish. Supply only the course-provided files to the loader, since the NumPy arrays contain pickled dictionaries.

```sh
: "${DEEPDISH_HOST:?Set DEEPDISH_HOST to your course SSH user and hostname}"
host="$DEEPDISH_HOST"
ssh "$host" 'mkdir -p ~/mlds_assignment3_compute/data'
scp data.py fedavg.py metrics.py ray_backend.py run.py validate.py evaluate.py \
  deepdish.sh requirements-compute.txt "$host:mlds_assignment3_compute/"
scp ~/Downloads/Assignment3-data/{train_data.npy,test_data.npy} "$host:mlds_assignment3_compute/data/"
ssh "$host"
```

On Deepdish, from inside the course Python environment:

```sh
cd ~/mlds_assignment3_compute
python -m pip install -r requirements-compute.txt
export A3_DATA="$PWD/data"
A3_ROUNDS=100 bash deepdish.sh 1668
```

This command reproduces the reported run with four Ray CPU slots. The script defaults to 50 rounds when `A3_ROUNDS` is omitted. Set `A3_RAY_SLOTS=2` if only two slots are available. The ten-round pilot writes checkpoints from which the main run resumes. The server writes newly computed outputs to `results/`.

| Command | Evidence |
| --- | --- |
| `python data.py prepare` | Counts and deterministic writer-local indices in `results/split.json`. |
| `python validate.py --suite fedavg` | Pooled-gradient equivalence, weighting, partial and tiny shards, controlled synthetic learning, checkpoint replay, split counts, and development-only training. |
| `python run.py --study clean-grid --rounds 100 --stop-after 10` | Pilot for the clean 4% and 10% grid at E=1 and E=5. |
| `python run.py --study clean-grid --rounds 100` | Four serial control runs, including round 0 and every global training and validation evaluation thereafter. |
| `python validate.py --suite laplace` | Laplace moments, tails, independence, repeatability, and the matched ten-round zero-scale run. |
| `python run.py --study noise-grid --rounds 100` | Positive-scale sweep with the validation-selected ten-client epoch count. |
| `python validate.py --suite writer-transfer --rounds 100` | Isolated versus federated models with matched local schedules, including labels absent for a given writer. |
| `python validate.py --suite ray` | Ten-round parity with two slots, out-of-order returns, and injected failure/recovery. |
| `python run.py --study ray-four --rounds 100` | Matched four-client actor run and timing traces. |
| `python run.py --freeze-selection --rounds 100` | Validation-only manifest with checkpoint hashes and the scale recommendation. |
| `python evaluate.py --manifest results/frozen.json` | Clean test correct counts, loss, accuracy, and class totals. |

Use matching `--rounds` and repeated `--seed` flags for every stage that consumes the study matrix. A run resumes from the last complete round when its configuration and split fingerprint match. For a custom single run, see `python run.py --help` and use a fresh `--out` directory. Each history stores counts, metrics, client selection, environment information and update/evaluation times. The first ten rounds include individual update weights, norms and timing. The separate test command requires a frozen configuration and validates the checkpoint hashes before opening the held-out file.

## Regenerate the figures on the Mac

From the local `assignment3/` directory, render the figures from the included evidence.

```sh
python3 -m pip install -r requirements-report.txt
python3 plot.py --results results_100 --out figures_100
```

The plotting command writes eight figures in PNG and PDF formats. To plot a fresh Deepdish run, copy back its numeric outputs with `rsync -az --exclude='*.pt' "$DEEPDISH_HOST:mlds_assignment3_compute/results/" results/` and pass `--results results` to `plot.py`. The course dataset and trained checkpoints are needed for fresh computation and test scoring.
