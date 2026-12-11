# Analytics (`analytics/`)

Two scripts turn the project into charts for the thesis. Both write 300 DPI PNGs and a JSON summary to `analytics/output/`, which is git-ignored.

| Script | Reads | Writes |
|---|---|---|
| `run_benchmarks.py` | `data/processed/` and the C99 core | `analytics/output/benchmarks/` |
| `analyze_prod_db.py` | `server/federative_har.db` (read-only) and `server/storage/model_v*.bin` | `analytics/output/production/` |

## Requirements

`numpy` and `matplotlib`, both in the root `requirements.txt`. Nothing else is needed: metrics such as the confusion matrix and F1 are computed with NumPy. Both scripts use the C core through `server/core_bridge.py`, which builds it with `core/build.py` if it's missing.

```bash
pip install -r requirements.txt
python data/prepare_dataset.py      # if data/processed/ doesn't exist yet
```

## Run

```bash
python analytics/run_benchmarks.py          # about 20 s, --rounds N to change the 15 rounds
python analytics/analyze_prod_db.py         # --db PATH for another database
```

- **`run_benchmarks.py`** runs entirely in memory with seed 42. It never opens the server database or `server/storage/`, and writes no temporary files. Clients train like the dummy client (5 epochs, batch size 32, learning rate 0.05 on raw features), and aggregation uses `server/aggregator.compute_fedavg`. The centralized runs reuse the `pretrain.py` recipe: z-scored features, a cosine learning rate from 0.05 to 0.003, with the scaling folded into the first layer afterwards.
- **`analyze_prod_db.py`** opens the database with `file:...?mode=ro`, so it can't change it, even while the server is running. If the database doesn't exist, it prints a message and exits. It reads the newest `model_vN.bin`, checks its SHA-256 against the database and evaluates it with `fh_predict`.

The test set is always `global_test.npz`: subjects 21–24, 3512 windows, never used for training.

## Charts

### Benchmarks (`output/benchmarks/`)

| File | Shows | Metrics |
|---|---|---|
| `01_convergence_comparison.png` | Test accuracy and test cross-entropy for rounds 0–15 in four regimes: centralized training (one epoch per round, plus a dotted line for the 60-epoch model), FedAvg from random weights on 10 IID clients, FedAvg from random weights on 10 non-IID clients (two subjects each), and a v0 pretrained on subjects 1–14 (`non_iid/client_0..6`), then fine-tuned with FedAvg on the unseen subjects 15–20 (`client_7..9`). | Accuracy (%), mean cross-entropy, per round |
| `02_confusion_matrix_and_f1.png` | The converged model (centralized, 60 epochs, the same recipe as the server's v0): a row-normalised 6×6 confusion matrix, and per-class precision, recall and F1. | Recall per cell (%), precision, recall, F1 |
| `03_catastrophic_forgetting_vs_replay.png` | The converged model after one local update on subjects 19–20 (`non_iid/client_9`). The update is either 10 epochs at learning rate 0.05 on a single class (run once for each of the six classes), or 2 epochs at learning rate 0.005 on a balanced buffer of 30 windows per class, like the app's `LiveReplayBuffer`. The right panel shows per-class recall for the worst single class. | Test accuracy (%), per-class recall (%) |
| `04_efficiency_benchmarks.png` | Left: the median time over 30 runs of `fh_preprocess_imu_window` (once per window) plus one `fh_train_batch` call, for batch sizes 32, 64, 128 and 256. Right: bytes one client uploads per round, comparing model weights with its features and with its raw 6-axis windows. | Milliseconds, bytes (log scale) |
| `benchmark_summary.json` | All values above, plus the confusion matrices and macro F1 of the centralized model and the final non-IID FedAvg model. | |

Results of the current run (seed 42, 15 rounds):

| Regime | Accuracy after round 15 |
|---|---|
| Centralized (one epoch per round) | 90.6% (the 60-epoch model: 90.5%) |
| FedAvg, IID | 85.9% |
| FedAvg, non-IID | 82.9% |
| Pretrained on subjects 1–14 + FedAvg on 15–20 | 87.5% (v0: 89.5%) |

- **Per-class results:** macro F1 is 0.90 for the centralized model and 0.77 for non-IID FedAvg. Most remaining errors are Walking windows predicted as Upstairs.
- **Forgetting:** how much a single-class update hurts depends on the class. Downstairs only drops global accuracy from 90.5% to 54.6%, Upstairs to 66.9%, Jogging to 64.9% and Walking to 85.2%. Sitting and Standing barely change it (90.2%, 90.4%), because the tilt features keep them apart. The balanced replay update keeps 90.2%.
- **Payload:** one model update is 9752 bytes (2438 float32), compared with 224 kB of features and 5.5 MB of raw windows for an average client with 1803 windows.
- **Timing:** feature extraction dominates. On the PC used, one batch of 32 takes about 0.34 ms to extract and 0.06 ms to train. Timings are machine-dependent.

### Production (`output/production/`)

| File | Shows | Metrics |
|---|---|---|
| `01_prod_model_progression.png` | Every row of `model_versions`, from v0 to vN. Accuracy is on the left axis, the average local loss on the right, and participants and total samples are labelled above each version. | `val_accuracy` (%), `avg_local_loss`, `participants_count`, `total_samples` |
| `02_prod_telemetry_breakdown.png` | `telemetry_logs`: submission outcomes, submissions by `platform` and `input_mode`, and the distribution of `train_time_ms` per platform. | Counts, `train_time_ms` (box plot with every point) |
| `03_prod_latest_confusion_matrix.png` | The newest `model_vN.bin` evaluated on `global_test.npz`. | Row-normalised confusion matrix, accuracy |
| `prod_summary.json` | Per-version data, status and platform counts, median training time, and the full evaluation of the newest model, including whether its SHA-256 matches the database. | |
