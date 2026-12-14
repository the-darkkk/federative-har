# Analytics (`analytics/`)

Two scripts turn the project into charts for the thesis. Both write 300 DPI PNGs with Ukrainian labels, plus a JSON summary with English keys, to `analytics/output/`, which is git-ignored.

| Script | Reads | Writes |
|---|---|---|
| `run_benchmarks.py` | `data/processed/`, the C99 core, and optional phone training reports | `analytics/output/benchmarks/` |
| `analyze_prod_db.py` | `server/federative_har.db` (read-only) and `server/storage/model_v*.bin` | `analytics/output/production/` |

## Requirements

`numpy` and `matplotlib`, both in the root `requirements.txt`. Metrics such as the confusion matrix and F1 are computed with NumPy, so nothing else is needed. Both scripts load the C core through `server/core_bridge.py`, which builds it with `core/build.py` if it's missing.

```bash
pip install -r requirements.txt
python data/prepare_dataset.py      # if data/processed/ doesn't exist yet
```

## Run

```bash
python analytics/run_benchmarks.py                            # about 20 s
python analytics/run_benchmarks.py --rounds 30                # more FedAvg rounds
python analytics/run_benchmarks.py --device-json report.json  # also check a phone report
python analytics/analyze_prod_db.py                           # --db PATH for another database
```

- **`run_benchmarks.py`** runs entirely in memory with seed 42.
  - It never opens the server database or `server/storage/`, and writes no temporary files.
  - Clients train like the dummy client: 5 epochs, batch size 32, learning rate 0.05, on raw features.
  - Aggregation uses `server/aggregator.compute_fedavg`.
  - Centralized runs reuse the `pretrain.py` recipe: z-scored features, a cosine learning rate from 0.05 to 0.003, then the scaling folded into the first layer.
- **`analyze_prod_db.py`** opens the database with `file:...?mode=ro`, so it can't change it, even while the server is running.
  - If the database doesn't exist, it prints a message and exits.
  - It reads the newest `model_vN.bin`, checks its SHA-256 against the database, and evaluates it with `fh_predict`.

All evaluations use `global_test.npz`: subjects 21–24, 3512 windows, never used for training.

## Phone parity reports

The Android app records every local training run. On the **Settings** tab (or on **Train**, under the last run), use **Save Last Training JSON** or **Copy JSON**. The report contains:

- the run settings, the SHA-256 of the `.npz` file, the initial and final weights, and the weight-delta L2 norm
- accuracy before and after training, overall and per class, on the local training windows
- the inference time, and the median `fh_train_batch` / `fh_predict` latency for batch sizes 32–256
- the 31 features `fh_preprocess_imu_window` produces for 32 synthetic windows, and the class probabilities of the final model on them

To check a report, put it in `analytics/device_runs/`, which is scanned automatically and git-ignored, or pass it with `--device-json`. For each report, `run_benchmarks.py`:

1. **Finds the shard.** It looks up the `.npz` in `data/processed/` by the SHA-256 of its bytes. File names alone are ambiguous, because `iid/` and `non_iid/` both contain `client_0.npz`.
2. **Re-runs the training on the PC.** It uses the same initial weights, epochs, learning rate and batch size, and the same batch order. The app shuffles with the C core's 32-bit LCG (`state = state * 1664525 + 1013904223`) in a Fisher–Yates shuffle, and the report records the seed.
3. **Regenerates the parity windows.** It rebuilds the same 32 synthetic IMU windows from the same LCG (seed 42) and preprocesses them.
4. **Compares.** It prints, and saves under `experiment_3.device_parity`, the maximum absolute difference between x86-64 and arm64-v8a for:
   - (a) the 31 features
   - (b) the class probabilities
   - (c) the 2438 updated weights

   It also shows PC and phone latencies side by side, and the hatched bars in chart 04 show the newest report.

A replay of a report produced by the app's own code on the PC gives `max |Δ| = 0` for features, probabilities and weights, with identical loss and accuracy. That confirms the batch order and arithmetic are reproduced exactly.

On a phone, small non-zero differences are possible: clang on arm64 may fuse multiply-adds, while GCC on x86-64 doesn't. Live Sensor reports can't be replayed, because the recorded windows stay on the phone. Their features, probabilities and latency are still compared.

PC latency is timed through ctypes with raw pointers. The remaining Python overhead is about 1 µs per `fh_predict` call, so PC `fh_predict × B` is slightly overstated next to the phone's direct `dart:ffi` calls.

## Charts

### Benchmarks (`output/benchmarks/`)

| File | Shows | Metrics |
|---|---|---|
| `01_convergence_comparison.png` | Test accuracy and test cross-entropy over 15 FedAvg rounds in four regimes (see below). | Accuracy (%), mean cross-entropy |
| `02_confusion_matrix_and_f1.png` | A 2×2 grid of row-normalised confusion matrices, one per regime's final model, each titled with its accuracy and macro-F1. | Recall per cell (%), accuracy, macro-F1 |
| `03_catastrophic_forgetting_vs_replay.png` | The converged centralized model after one local update on subjects 19–20 (`non_iid/client_9`), in five settings (see below). | Test accuracy (%), per-class recall (%) |
| `04_efficiency_benchmarks.png` | Left: median time for `fh_preprocess_imu_window × B`, one `fh_train_batch` call and `fh_predict × B`, for B = 32, 64, 128 and 256. It adds phone bars when a report is present. Right: bytes one client uploads per round, weights compared with features and raw 6-axis windows. | Milliseconds, bytes (log scale) |
| `benchmark_summary.json` | All of the above. For every regime it includes the confusion matrix, per-class precision, recall and F1, accuracy and macro-F1. It also includes the ablation results and the device parity checks. | |

The four regimes in charts 01 and 02:

- **Centralized:** 60 epochs, drawn at 4 epochs per round on the shared axis.
- **FedAvg IID:** from random weights, 10 IID clients.
- **FedAvg non-IID:** from random weights, 10 non-IID clients with two subjects each.
- **Pretrained v0 + FedAvg:** v0 pretrained on subjects 1–14 (`non_iid/client_0..6`), then FedAvg on subjects 15–20 (`client_7..9`).

The five local-update settings in chart 03:

| Setting | Data | Learning rate | Epochs |
|---|---|---|---|
| Single class, aggressive | Walking only | 0.05 | 10 |
| Single class, gentle | Walking only | 0.005 | 2 |
| Balanced, aggressive | 6 × 30 = 180 windows | 0.05 | 10 |
| Balanced, gentle | 6 × 30 = 180 windows | 0.005 | 2 |
| App scenario | Sitting + Walking, 2 × 20 = 40 windows | 0.005 | 2 |

### Results of the current run (seed 42)

**Experiment 1: final models after 15 rounds**

| Regime | Accuracy | Macro-F1 |
|---|---|---|
| Centralized, 60 epochs | 90.5% | 0.901 |
| FedAvg from random weights, IID | 85.9% | 0.808 |
| FedAvg from random weights, non-IID | 82.9% | 0.769 |
| Pretrained v0 (subjects 1–14) + FedAvg on subjects 15–20 | 87.5% | 0.855 |

**Experiment 2: local updates to the 90.5% model**

| Update | Accuracy | Macro-F1 |
|---|---|---|
| Walking only, lr 0.05, 10 epochs | 85.2% | 0.792 |
| Walking only, lr 0.005, 2 epochs | 90.3% | 0.890 |
| Balanced 6 × 30, lr 0.05, 10 epochs | 87.3% | 0.856 |
| Balanced 6 × 30, lr 0.005, 2 epochs | 90.3% | 0.899 |
| App scenario, Sitting + Walking 2 × 20, lr 0.005, 2 epochs | 90.8% | 0.903 |

The learning rate and epoch count matter about as much as class balance. With the aggressive setting, Walking-only training drops Downstairs recall from 86% to 30%. The app's gentle preset keeps global accuracy at about 90% in every setting.

**Experiment 3: efficiency on the PC (x86-64)**

- One batch of 32 takes 0.05 ms in `fh_train_batch` and 0.06 ms in `fh_predict × 32`.
- Feature extraction for the same 32 windows takes 0.35 ms.
- One model update is 9752 bytes, compared with 224 kB of features and 5.5 MB of raw windows for an average client with 1803 windows.

### Production (`output/production/`)

| File | Shows | Metrics |
|---|---|---|
| `01_prod_model_progression.png` | Every row of `model_versions`. Accuracy is on the left axis, average local loss on the right, and each version is labelled with its client count and total windows. | `val_accuracy` (%), `avg_local_loss`, `participants_count`, `total_samples` |
| `02_prod_telemetry_breakdown.png` | `telemetry_logs`: submission outcomes, submissions by `platform` and `input_mode`, and the distribution of `train_time_ms` per platform. | Counts, `train_time_ms` (box plot with every point) |
| `03_prod_latest_confusion_matrix.png` | The newest `model_vN.bin` evaluated on `global_test.npz`. | Row-normalised confusion matrix, accuracy |
| `prod_summary.json` | Per-version data, status and platform counts, median training time, and the full evaluation of the newest model, including whether its SHA-256 matches the database. | |
