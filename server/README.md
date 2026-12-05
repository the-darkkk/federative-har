# Federated Learning Server (`server/`)

The server is built with FastAPI. It coordinates federated learning rounds, runs FedAvg (averaging client weights, weighted by sample count) and stores model versions in SQLite through SQLAlchemy. It scores every model on `data/processed/global_test.npz` using the same C99 core the clients run.

The model is `31 -> 64 -> 6`. Each client turns a synchronized 128-sample window of accelerometer and gyroscope data (6-axis IMU) into 31 features (see [`core/README.md`](../core/README.md)), so a weights payload is **2438 `float32` values = 9752 bytes**.

Run all commands from the repo root.

## 1. Quickstart (end to end)

```bash
pip install -r requirements.txt

# 1. Build the C core: core/build/federative_har.dll / libfederative_har.so
python core/build.py --test

# 2. Prepare the dataset: writes data/processed/**/*.npz with X [N, 31]
python data/prepare_dataset.py

# 3. Pretrain the baseline model v0: writes server/storage/pretrained_v0.bin
#    (or skip this and start with AUTO_PRETRAIN=1, which does it on first start)
python server/pretrain.py

# 4. Start the server
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

### What happens on startup

When the database is empty, the server creates v0 like this:

1. If `server/storage/pretrained_v0.bin` exists and holds exactly 2438 floats, it becomes v0.
2. Otherwise, if `AUTO_PRETRAIN=1`, the server pretrains on `centralized_train.npz` at startup, which takes a few seconds, and saves `pretrained_v0.bin`.
3. Otherwise (the default, `AUTO_PRETRAIN=0`) v0 starts from random weights (`fh_init_weights`, `INIT_SEED`).

To get a pretrained v0 without the flag, run `python server/pretrain.py` once before starting the server.

In every case v0 is scored on `global_test.npz` and saved as `storage/model_v0.bin` together with a database record. The uvicorn log shows which source was used.

When the database already exists, the server resumes from its newest model. If that model's size doesn't match the current architecture, for example 1478-float weights from the Stage 4.5 16-feature model, startup stops with an error that points to section 2.

### Pretraining (`server/pretrain.py`)

The script trains on `centralized_train.npz` with the C core's `fh_train_batch`:

- 60 epochs
- batch size 32
- learning rate following a cosine curve from 0.05 down to 0.003

It reports one line at the end:

```
epochs=60 final_train_loss=0.0695 val_accuracy=0.9052 weights=.../pretrained_v0.bin (2438 floats)
```

During training the features are z-scored (shifted and scaled to mean 0, standard deviation 1), because unscaled features train poorly with plain SGD. The scaling is then built into the first layer (`W1' = W1 / std`, `b1' = b1 - W1' @ mean`). So `pretrained_v0.bin` takes the raw 31 features that every client produces.

Validation accuracy on the 4 held-out test subjects is about **90%** (0.9052), up from about 73% with the Stage 4.5 accelerometer-magnitude features and about 26% for random weights.

- Sitting and Standing are now classified almost perfectly. The gravity-direction features (16–18) show whether the thigh, and the phone in the pocket, is horizontal or vertical.
- Most remaining errors are Walking windows predicted as Upstairs.
- The script prints a note when accuracy is below 85%, which usually means the dataset wasn't regenerated.

Options: `--epochs`, `--batch-size`, `--lr-max`, `--lr-min`, `--seed`, `--train`, `--test`, `--output`.

## 2. Resetting state

The server resumes from `server/federative_har.db` and the checkpoints in `server/storage/model_v*.bin`. Delete both:

- when you start a new experiment
- after you change the model dimensions or the feature extractor

**Upgrading from Stage 4.5 (16 features) to 6-axis IMU (31 features):** delete the database, the checkpoints and the old `pretrained_v0.bin` (1478 floats), then regenerate the dataset and pretrain. A 1478-float `pretrained_v0.bin` is ignored anyway, because its size is wrong, but deleting it keeps things clear.

```bash
python core/build.py
python data/prepare_dataset.py
rm -f server/federative_har.db server/storage/model_v*.bin server/storage/pretrained_v0.bin
python server/pretrain.py
```

In normal use, keep `pretrained_v0.bin` unless you also want to pretrain again.

Bash:

```bash
rm -f server/federative_har.db
rm -f server/storage/model_v*.bin
```

PowerShell:

```powershell
Remove-Item server\federative_har.db -ErrorAction SilentlyContinue
Remove-Item server\storage\model_v*.bin -ErrorAction SilentlyContinue
```

To also rebuild the baseline:

```bash
rm -f server/storage/pretrained_v0.bin
python server/pretrain.py
```

Clients keep their own copy of the model. After a reset, have each phone tap **Connect & Sync** so it downloads the new v0. A phone still on the old model gets a `409` when it submits, which makes it sync too.

## 3. Configuration

All settings are environment variables.

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///server/federative_har.db` | SQLAlchemy URL. PostgreSQL (`postgresql+psycopg://user:pass@host:5432/db`) works without code changes. |
| `MIN_CLIENTS` | `3` | Number of accepted updates that triggers FedAvg immediately. |
| `ROUND_TIMEOUT_SEC` | `30.0` | Seconds after which a round with at least 1 update is aggregated anyway. |
| `IN_DIM` / `HID_DIM` / `OUT_DIM` | `31` / `64` / `6` | Model dimensions. `IN_DIM` must match the C core's `fh_feature_dim()`, which the server checks on startup. |
| `INIT_SEED` | `42` | Seed for random initialisation and pretraining. |
| `STORAGE_DIR` | `server/storage` | Where `model_vN.bin` checkpoints are stored. |
| `GLOBAL_TEST_PATH` | `data/processed/global_test.npz` | Test set the server scores models on. |
| `CENTRALIZED_TRAIN_PATH` | `data/processed/centralized_train.npz` | Training set for pretraining. |
| `PRETRAINED_WEIGHTS_PATH` | `server/storage/pretrained_v0.bin` | Pretrained baseline, used as v0 whenever it exists. |
| `AUTO_PRETRAIN` | `0` | `1`: if `pretrained_v0.bin` is missing, pretrain it on startup. `0`: v0 is random weights in that case. |
| `PRETRAIN_EPOCHS` | `60` | Epochs for startup pretraining and the default for `pretrain.py`. |

`WEIGHTS_COUNT` is calculated from the dimensions (`in*hid + hid + hid*out + out = 2438`) and checked against `fh_weights_len` in the C core.

All `*.bin` files in `server/storage/` are git-ignored.

## 4. API (`/api/v1`)

Swagger UI is at `http://localhost:8000/docs` and ReDoc at `/redoc`. From a phone, use the PC's LAN IP instead of `localhost`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Status, current model version and database backend. |
| `GET` | `/api/v1/model/latest` | Metadata of the current model: `version`, `in_dim` (31), `hid_dim`, `out_dim`, `weights_count` (2438), `sha256`, `val_accuracy`, `avg_local_loss`, `participants_count`, `total_samples`, `created_at`. |
| `GET` | `/api/v1/model/latest/weights` | 9752 raw bytes (`application/octet-stream`), with `X-Model-Version` and `X-Weights-Sha256` headers. |
| `POST` | `/api/v1/model/submit` | Submits a client update (multipart). Responses are listed below. |
| `GET` | `/api/v1/round/status` | `target_version`, `accepted_clients`, `min_clients`, `seconds_remaining`. |
| `GET` | `/api/v1/models/history` | All model versions, oldest first, with their metrics. |
| `GET` | `/api/v1/telemetry` | Recent submission log (`?limit=`, default 50). |

### `POST /api/v1/model/submit`

The request is `multipart/form-data` with these fields:

| Field | Type | Notes |
|---|---|---|
| `client_id` | string | Unique per device. |
| `base_version` | int | The model version training started from. |
| `sample_count` | int | Number of windows trained on. Used to weight the client in FedAvg. |
| `local_loss` | float | Mean cross-entropy loss. |
| `local_accuracy` | float, optional | |
| `platform` | string | `dummy_pc`, `android`, ... |
| `input_mode` | string | `dataset` or `sensor`. |
| `train_time_ms` | float, optional | |
| `weights` | file | Exactly 9752 bytes, 2438 `float32` values laid out as `[W1, b1, W2, b2]`. |

Responses:

- **`200`** with `status`:
  - `accepted`
  - `duplicate`: this client already submitted for the current round.
- **`409`**: `base_version` isn't the current version. The body includes the latest model metadata.
- **`422`**: wrong byte length, or `NaN`/`Inf` values in the weights.

## 5. Tests

```bash
python -m pytest -v
```

The suite runs from the repo root and covers:

- the C core through ctypes
- the server API: aggregation, stale and duplicate submissions, invalid payloads, timeouts, the three ways v0 is created, and rejection of a stale database
- dummy clients against the server, starting from both random and pretrained v0

Tests use temporary databases and never touch `server/storage/`.
