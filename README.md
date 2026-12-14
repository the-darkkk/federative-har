# federative-har

Federated learning for human activity recognition (HAR) on phones. Each device trains a small neural network on its own motion data. Only the weights go to a server, which averages them (FedAvg) into a new global model. The raw sensor data never leaves the device.

The model recognises 6 activities: Downstairs, Upstairs, Walking, Jogging, Sitting and Standing. It works on 2.56 s windows of accelerometer and gyroscope data (6-axis IMU). Each window is reduced to 31 features, which feed an MLP with 31 inputs, 64 hidden units and 6 outputs.

## What's implemented

- **C99 core (`core/`)**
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

## Layout

```
core/        C99 library: features, MLP inference and SGD (federative_har.c/.h), build.py, tests
data/        prepare_dataset.py: MotionSense -> data/processed/*.npz (31 features per window)
server/      FastAPI FedAvg server, SQLite models and telemetry, pretrain.py
client/
  dummy/       Python client that trains on an .npz shard
  flutter_app/ Android app; native/CMakeLists.txt builds core/ for the APK
analytics/   benchmark and production charts, phone parity verifier
tests/       pytest suite for the core bindings, server and dummy client
```

## Quick start

Requirements:

- Python 3.10+
- `gcc` (MinGW-w64 on Windows)
- the Flutter SDK, Android SDK and NDK, for the app only

All commands run from the repo root.

**1. Install and build the core**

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

**2. Prepare the dataset**

This downloads MotionSense if it's missing and writes `data/processed/`.

```bash
python data/prepare_dataset.py
```

**3. Start the server: pick a scenario**

Both scenarios use the same subjects 1–20. Pretraining uses `centralized_train.npz`, and the dummy shards in `iid/` and `non_iid/` are the same windows split between clients. Pick one scenario per experiment. Dummy rounds on top of a pretrained v0 just train on the same data again.

*A. Pretrained baseline (default)*

`pretrain.py` trains v0 centrally (about 90% test accuracy) and saves `server/storage/pretrained_v0.bin`, which the server loads as v0. Alternatively, start the server with `AUTO_PRETRAIN=1` and it pretrains on first start if the file is missing. Federated rounds then fine-tune it with new data, typically live recordings from phones (step 4).

```bash
python server/pretrain.py
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

*B. Federated training from scratch*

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

The API docs are at `http://localhost:8000/docs`. To switch scenarios, reset the server (see below).

**4. Android app: dataset and live training**

```bash
cd client/flutter_app
flutter pub get
flutter build apk --debug --target-platform android-arm64
adb install -r build/app/outputs/flutter-apk/app-debug.apk
adb push ../../data/processed/non_iid/client_0.npz /sdcard/Download/
```

In the app, open **Settings**, enter `http://<PC LAN IP>:8000` and tap **Connect & Sync**. Then on **Train**:

- **Dataset mode:** import the `.npz` shard and train on it. The phone acts as one more client, like the dummy ones in scenario B.
- **Live Sensor mode:** record your own labelled windows. Pick an activity, tap **Record 20 Windows** and do that activity with the phone in your pocket. Record at least 2 activities, then tap **Train & Submit Weights**. The phone fine-tunes the global model on how you move, which is the main use of scenario A.

**5. Export a training report from the phone**

After a training run, tap **Save Last Training JSON** on **Settings** (or under the run on **Train**), or **Copy JSON**. The save dialog lets you pick the folder, for example Downloads. Then copy the file to the PC and check it against the PC build of the core:

```bash
adb pull /sdcard/Download/android_training_report_<timestamp>.json analytics/device_runs/
python analytics/run_benchmarks.py     # scans analytics/device_runs/*.json
```

For dataset-mode runs, the PC finds the same `.npz` by its SHA-256 and replays the training with the same seed and batch order. It then prints the max |Δ| between x86-64 and arm64-v8a for the IMU features, the probabilities and the 2438 weights, with the latencies side by side.

**Run the tests**

```bash
python -m pytest
cd client/flutter_app && flutter analyze && flutter test
```

**Charts and benchmarks**

```bash
python analytics/run_benchmarks.py                            # in memory, about 20 s
python analytics/run_benchmarks.py --device-json report.json  # plus a phone report
python analytics/analyze_prod_db.py                           # reads server/federative_har.db read-only
```

Both write 300 DPI PNGs with Ukrainian labels, plus JSON summaries, to `analytics/output/`. See `analytics/README.md` for what each chart shows.

**Reset the server**

Do this before a new experiment, or after changing the model or the features.

```bash
rm -f server/federative_har.db server/storage/model_v*.bin
```

## Documentation

| Part | Details |
|---|---|
| [`core/README.md`](core/README.md) | Feature list, C API, weight layout |
| [`data/README.md`](data/README.md) | Dataset processing and output files |
| [`server/README.md`](server/README.md) | Startup behaviour, pretraining, configuration, API |
| [`client/README.md`](client/README.md) | Dummy client, Android app setup, Wi-Fi connection, live fine-tuning |
| [`analytics/README.md`](analytics/README.md) | Benchmark and production charts for the thesis |

## Dataset attribution

This project uses the **MotionSense** dataset by Mohammad Malekzadeh, Richard G. Clegg, Andrea Cavallaro and Hamed Haddadi: [github.com/mmalekzadeh/motion-sense](https://github.com/mmalekzadeh/motion-sense). The dataset is released under the MIT License. It is not included in this repository: `data/prepare_dataset.py` downloads it from the original source.

> M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi. *Mobile Sensor Data Anonymization.* Proceedings of the International Conference on Internet of Things Design and Implementation (IoTDI '19), 2019.

## License

MIT, see [LICENSE](LICENSE). MotionSense keeps its own MIT license and copyright.
