# federative-har

Federated learning for human activity recognition (HAR) on phones. Each device trains a small neural network on its own motion data. Only the weights go to a server, which averages them (FedAvg) into a new global model. The raw sensor data never leaves the device.

The model recognises 6 activities: Downstairs, Upstairs, Walking, Jogging, Sitting and Standing. Accelerometer and gyroscope data (6-axis IMU) is sampled at 50 Hz and cut into 2.56 s windows of 128 samples. Each window is reduced to 31 features, which feed an MLP with 31 inputs, 64 hidden units and 6 outputs (`31 -> 64 -> 6`, 2438 weights).

- [GitHub Repository](https://github.com/the-darkkk/federative-har)
- [GitHub Releases (APK)](https://github.com/the-darkkk/federative-har/releases): prebuilt Android ARM64 APK

## Project information

> Coursework project developed at the Faculty of Electronics and Computer Technologies, Ivan Franko National University of Lviv (LNU).

| Field | Details |
|---|---|
| **Author** | O. Harhas |
| **Supervisor** | Assistant A. Patynko |
| **Year** | 2026 |
| **Project type** | Cross-platform federated learning system for human activity recognition |
| **Tech stack** | C, Python 3.10+, FastAPI, SQLite, NumPy, Flutter / Dart (`dart:ffi`) |

## What's implemented

- **C core (`core/`)**
  - One dependency-free library: feature extraction, inference and SGD training.
  - The server, the data pipeline and both clients use this same code, so every part computes identical features and gradients.
- **Data pipeline (`data/`)**
  - Turns MotionSense recordings into 31-feature `.npz` shards.
  - Splits by subject: subjects 1–20 for training, 21–24 held out for testing.
  - Produces a centralized training set, 10 IID client shards and 10 non-IID client shards (one pair of subjects per client).
- **Server (`server/`)**
  - FastAPI server that runs FedAvg rounds, weighted by each client's sample count.
  - Stores model versions and per-submission telemetry in SQLite.
  - Scores every model on the held-out test set.
  - v0 is a centrally pretrained baseline (about 90% test accuracy) if one exists, otherwise random weights. `AUTO_PRETRAIN=1` makes the server build the baseline itself.
- **Python dummy client (`client/dummy/`)**
  - Desktop client that trains on a `.npz` shard and submits its update.
  - Run several at once to simulate a federated round.
- **Android app (`client/flutter_app/`)**, Flutter with `dart:ffi`:
  - live activity recognition from the accelerometer and gyroscope, with a step counter
  - playback of `.npz` dataset windows, checked against the true labels
  - on-device training on an imported shard or on your own labelled recordings, then submitting the weights
  - live round status, and a history chart of each model version's accuracy and loss
  - export of the last training run as JSON (settings, timings, per-class accuracy, weights and parity data)
  - Material You colours with a light/dark theme switch
- **Analytics (`analytics/`)**
  - In-memory benchmarks: FedAvg convergence, confusion matrices, a forgetting ablation, and timing and payload size.
  - A cross-platform parity check that replays a phone's training run on the PC and reports the max |Δ| of features, probabilities and weights.
  - Read-only charts of the production database.

## Architecture and components

| Directory | Purpose | Documentation |
|---|---|---|
| `core/` | C library: features, MLP inference and SGD (`federative_har.c/.h`), `build.py`, tests | [core/README.md](https://github.com/the-darkkk/federative-har/blob/main/core/README.md) |
| `data/` | `prepare_dataset.py`: MotionSense → `data/processed/*.npz` (31 features per window) | [data/README.md](https://github.com/the-darkkk/federative-har/blob/main/data/README.md) |
| `server/` | FastAPI FedAvg server, SQLite models and telemetry, `pretrain.py` | [server/README.md](https://github.com/the-darkkk/federative-har/blob/main/server/README.md) |
| `client/dummy/` | Python client that trains on an `.npz` shard | [client/README.md](https://github.com/the-darkkk/federative-har/blob/main/client/README.md) |
| `client/flutter_app/` | Android app; `native/CMakeLists.txt` builds `core/` for the APK | [client/README.md](https://github.com/the-darkkk/federative-har/blob/main/client/README.md) |
| `analytics/` | Benchmark and production charts, phone parity verifier | [analytics/README.md](https://github.com/the-darkkk/federative-har/blob/main/analytics/README.md) |
| `tests/` | pytest suite for the core bindings, server and dummy client | [tests/](https://github.com/the-darkkk/federative-har/tree/main/tests) |

```
core/        C library: features, MLP inference and SGD (federative_har.c/.h), build.py, tests
data/        prepare_dataset.py: MotionSense -> data/processed/*.npz (31 features per window)
server/      FastAPI FedAvg server, SQLite models and telemetry, pretrain.py
client/
  dummy/       Python client that trains on an .npz shard
  flutter_app/ Android app; native/CMakeLists.txt builds core/ for the APK
analytics/   benchmark and production charts, phone parity verifier
tests/       pytest suite for the core bindings, server and dummy client
docs/        app screenshots
```

## Quick start: build and run from scratch

Requirements:

- Python 3.10+
- `gcc` (MinGW-w64 on Windows)
- the Flutter SDK, Android SDK and NDK, only if you build the app yourself

All commands run from the repo root.

### 1. Install and build the core

```bash
pip install -r requirements.txt
python core/build.py --test
```

`core/build.py` compiles for the host it runs on, with `gcc -O3 -std=c99`, into `core/build/`:

| Platform | Command | Output |
|---|---|---|
| Windows (MinGW-w64) | `python core/build.py` | `core/build/federative_har.dll` |
| Linux | `python core/build.py` | `core/build/libfederative_har.so` |
| Android arm64-v8a | built automatically by `flutter build apk` (Gradle runs `client/flutter_app/native/CMakeLists.txt`) | `lib/arm64-v8a/libfederative_har.so` inside the APK |

To build the Android library on its own, use the SDK's CMake and NDK:

```bash
SDK=$HOME/Android/Sdk   # Windows: $LOCALAPPDATA/Android/Sdk
cmake -S client/flutter_app/native -B build-android -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$SDK/cmake/3.22.1/bin/ninja \
  -DCMAKE_TOOLCHAIN_FILE=$SDK/ndk/<version>/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DCMAKE_BUILD_TYPE=Release
cmake --build build-android      # -> build-android/libfederative_har.so
```

Details: [core/README.md](https://github.com/the-darkkk/federative-har/blob/main/core/README.md)

### 2. Prepare the dataset

This downloads MotionSense if it's missing and writes `data/processed/`.

```bash
python data/prepare_dataset.py
```

Details: [data/README.md](https://github.com/the-darkkk/federative-har/blob/main/data/README.md)

### 3. Start the server: pick a scenario

Both scenarios use the same subjects 1–20. Pretraining uses `centralized_train.npz`, and the dummy shards in `iid/` and `non_iid/` are the same windows split between clients. Pick one scenario per experiment. Dummy rounds on top of a pretrained v0 just train on the same data again.

**A. Pretrained baseline (default)**

`pretrain.py` trains v0 centrally (about 90% test accuracy) and saves `server/storage/pretrained_v0.bin`, which the server loads as v0. Alternatively, start the server with `AUTO_PRETRAIN=1` and it pretrains on first start if the file is missing. Federated rounds then fine-tune it with new data, typically live recordings from phones (step 4).

```bash
python server/pretrain.py
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

**B. Federated training from scratch**

Without `pretrained_v0.bin` (and with the default `AUTO_PRETRAIN=0`), v0 starts from random weights and only clients train it. Use this to compare federated training with central pretraining. If you pretrained earlier, delete that file too.

```bash
rm -f server/federative_har.db server/storage/model_v*.bin server/storage/pretrained_v0.bin
MIN_CLIENTS=10 uvicorn server.main:app --host 0.0.0.0 --port 8000
```

In a second terminal, run 10 non-IID clients for 5 rounds:

```bash
for i in $(seq 0 9); do
  python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_$i.npz --client-id dummy_$i --rounds 5 &
done
wait
```

PowerShell users set variables with `$env:NAME = "value"` (for example `$env:AUTO_PRETRAIN = "1"`) and launch the clients with `Start-Process`, as in `client/README.md`.

In our runs, accuracy jumps from about 2% (random v0) to about 81% after the first round and then levels off at 82–85%. That's a few points below the 90% from central pretraining, on data that never left the clients. The **History** tab and `GET /api/v1/models/history` show the accuracy of each round.

The API docs are at `http://localhost:8000/docs`. To switch scenarios, reset the server (step 6).

Details: [server/README.md](https://github.com/the-darkkk/federative-har/blob/main/server/README.md) and [client/README.md](https://github.com/the-darkkk/federative-har/blob/main/client/README.md)

### 4. Install the Android app

**Option 1: prebuilt APK (recommended).** Download `federative-har-v<version>-arm64.apk` from [GitHub Releases](https://github.com/the-darkkk/federative-har/releases) and install it. This needs no Android Studio, Flutter or NDK. Install it either way:

- open the file on the phone (allow installs from unknown sources)
- or run `adb install -r federative-har-v<version>-arm64.apk` from a PC

**Option 2: build from source.** This needs Flutter, the Android SDK and the NDK. Gradle also compiles the C core.

```bash
cd client/flutter_app
flutter pub get
flutter build apk --debug --target-platform android-arm64
adb install -r build/app/outputs/flutter-apk/app-debug.apk
```

For a release build, use `flutter build apk --release --target-platform android-arm64`. The APK is written to `build/app/outputs/flutter-apk/app-release.apk`.

**Copy a dataset shard to the phone** for dataset mode:

```bash
adb push data/processed/non_iid/client_0.npz /sdcard/Download/
```

In the app, open **Settings**, enter `http://<PC LAN IP>:8000` and tap **Connect & Sync**. Then on **Train**:

- **Dataset mode:** import the `.npz` shard and train on it. The phone acts as one more client, like the dummy ones in scenario B.
- **Live Sensor mode:** record your own labelled windows. Pick an activity, tap **Record 20 Windows** and do that activity with the phone in your pocket. Record at least 2 activities, then tap **Train & Submit Weights**. The phone fine-tunes the global model on how you move, which is the main use of scenario A.

Details: [client/README.md](https://github.com/the-darkkk/federative-har/blob/main/client/README.md)

### 5. Export a training report, check parity and run the benchmarks

After a training run, tap **Save Last Training JSON** on **Settings** (or under the run on **Train**), or **Copy JSON**. The save dialog lets you pick the folder, for example Downloads. Then copy the file to the PC and check it against the PC build of the core:

```bash
adb pull /sdcard/Download/android_training_report_<timestamp>.json analytics/device_runs/
python analytics/run_benchmarks.py     # scans analytics/device_runs/*.json
```

For dataset-mode runs, the PC finds the same `.npz` by its SHA-256 and replays the training with the same seed and batch order. It then prints the max |Δ| between x86-64 and arm64-v8a for the IMU features, the probabilities and the 2438 weights, with the latencies side by side.

**Charts and benchmarks**

```bash
python analytics/run_benchmarks.py                            # in memory, about 20 s
python analytics/run_benchmarks.py --device-json report.json  # plus a phone report
python analytics/analyze_prod_db.py                           # reads server/federative_har.db read-only
```

Both write 300 DPI PNGs with Ukrainian labels, plus JSON summaries, to `analytics/output/`.

**Run the tests**

```bash
python -m pytest
cd client/flutter_app && flutter analyze && flutter test
```

Details: [analytics/README.md](https://github.com/the-darkkk/federative-har/blob/main/analytics/README.md)

### 6. Reset the server

Do this before a new experiment, or after changing the model or the features.

```bash
rm -f server/federative_har.db server/storage/model_v*.bin
```

Details: [server/README.md](https://github.com/the-darkkk/federative-har/blob/main/server/README.md#2-resetting-state)

## REST API

All endpoints are under `/api/v1`. Swagger UI is at `http://localhost:8000/docs`. From a phone, use the PC's LAN IP instead of `localhost`.

**`GET /api/v1/model/latest`**: metadata of the current global model. The weights themselves (9752 raw bytes) come from `GET /api/v1/model/latest/weights`.

```bash
curl http://localhost:8000/api/v1/model/latest
```

```json
{
  "version": 10,
  "in_dim": 31,
  "hid_dim": 64,
  "out_dim": 6,
  "weights_count": 2438,
  "sha256": "d45c2e199b62551abc3adde7d7d8ac04a89a7ec7a7d18a61169551913b197d76",
  "val_accuracy": 0.8662,
  "avg_local_loss": 0.2299,
  "participants_count": 3,
  "total_samples": 5412,
  "created_at": "2026-12-14T02:58:25.991305"
}
```

**`POST /api/v1/model/submit`**: submits a client update as `multipart/form-data`. `weights` must be exactly 9752 bytes: 2438 `float32` values laid out as `[W1, b1, W2, b2]`.

```bash
curl -X POST http://localhost:8000/api/v1/model/submit \
  -F client_id=dummy_0 -F base_version=10 -F sample_count=540 \
  -F local_loss=0.31 -F local_accuracy=0.88 -F platform=dummy_pc \
  -F input_mode=dataset -F train_time_ms=120 -F weights=@weights.bin
```

```json
{
  "status": "accepted",
  "message": "Model update accepted",
  "accepted_clients": 1,
  "min_clients": 3
}
```

Other responses:

- **`200`** with `"status": "duplicate"`: this client already submitted for the current round.
- **`409`**: `base_version` is stale. The body includes `latest_model` with the current metadata.
- **`422`**: wrong byte length, or `NaN`/`Inf` values in the weights.

**`GET /api/v1/models/history`**: all model versions, oldest first. Each entry has the same fields as `/model/latest`.

```json
[
  { "version": 0, "val_accuracy": 0.0248, "avg_local_loss": 0.0, "participants_count": 0, "total_samples": 0, "...": "..." },
  { "version": 1, "val_accuracy": 0.7665, "avg_local_loss": 0.5607, "participants_count": 3, "total_samples": 5409, "...": "..." }
]
```

The server also has `GET /api/v1/health`, `GET /api/v1/round/status` and `GET /api/v1/telemetry`.

Details: [server/README.md](https://github.com/the-darkkk/federative-har/blob/main/server/README.md)

## Using the mobile app

1. **Monitor**
   - **Live Sensor:** recognises the activity live from 50 Hz accelerometer and gyroscope windows, with class probabilities, IMU telemetry and a step counter.
   - **Dataset (.npz):** plays back windows from an imported shard and compares each prediction with the true label.
2. **Train**
   - **Dataset (.npz):** trains on an imported shard.
   - **Live Sensor:** record at least 2 activities into the replay buffer (20 windows per tap, up to 30 per class), pick the epochs and learning rate, then tap **Train & Submit Weights**.
   - The **Last Training Run** card shows the results and the JSON export buttons.
3. **History**: the accuracy and loss chart for each model version, plus one card per version with its clients, samples and SHA-256.
4. **Settings**:
   - the server URL and **Connect & Sync**
   - round status: accepted clients out of the quorum, and the time left
   - the theme
   - the communication log, with a copy button
   - **Save Last Training JSON** / **Copy JSON**

## Screenshots

<table>
  <tr>
    <td align="center"><img src="docs/screenshot_2.png" width="230" alt="Monitor tab"><br><sub>Monitor: live recognition, IMU telemetry, step counter</sub></td>
    <td align="center"><img src="docs/screenshot_1.png" width="230" alt="Train tab"><br><sub>Train: Live Sensor mode with a two-class replay buffer</sub></td>
    <td align="center"><img src="docs/screenshot_0.png" width="230" alt="History tab"><br><sub>History: accuracy and loss across versions v0–v18</sub></td>
  </tr>
</table>

## Dataset attribution

This project uses the **MotionSense** dataset by Mohammad Malekzadeh, Richard G. Clegg, Andrea Cavallaro and Hamed Haddadi: [github.com/mmalekzadeh/motion-sense](https://github.com/mmalekzadeh/motion-sense). The dataset is released under the MIT License. It is not included in this repository: `data/prepare_dataset.py` downloads it from the original source.

> M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi. *Mobile Sensor Data Anonymization.* Proceedings of the International Conference on Internet of Things Design and Implementation (IoTDI '19), 2019.

## License

MIT, see [LICENSE](https://github.com/the-darkkk/federative-har/blob/main/LICENSE). MotionSense keeps its own MIT license and copyright.
