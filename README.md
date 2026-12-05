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
  - Starts from a pretrained baseline v0 at about 90% test accuracy.
- **Python dummy client (`client/dummy/`)**
  - Desktop client that trains on a `.npz` shard and submits its update.
  - Run several at once to simulate a federated round.
- **Android app (`client/flutter_app/`)**, Flutter with `dart:ffi`:
  - live activity recognition from the accelerometer and gyroscope, with a step counter
  - playback of `.npz` dataset windows, checked against the true labels
  - on-device training on an imported shard or on your own labelled recordings, then submitting the weights
  - live round status, and a history chart of each model version's accuracy and loss
  - Material You colours with a light/dark theme switch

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

**2. Prepare the dataset**

This downloads MotionSense if it's missing and writes `data/processed/`.

```bash
python data/prepare_dataset.py
```

**3. Pretrain the baseline and start the server**

```bash
python server/pretrain.py
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

The API docs are at `http://localhost:8000/docs`.

**4a. Run a round with dummy clients** (Bash; for PowerShell see `client/README.md`)

```bash
for i in 0 1 2; do
  python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_$i.npz --client-id dummy_$i &
done
wait
```

**4b. Build and install the Android app**

```bash
cd client/flutter_app
flutter pub get
flutter build apk --debug --target-platform android-arm64
adb install -r build/app/outputs/flutter-apk/app-debug.apk
adb push ../../data/processed/non_iid/client_0.npz /sdcard/Download/
```

In the app:

1. Open **Logs & Server** and enter `http://<PC LAN IP>:8000`.
2. Tap **Connect & Sync**.
3. Import the `.npz` file on the **Train MVP** tab.

**Run the tests**

```bash
python -m pytest
cd client/flutter_app && flutter analyze && flutter test
```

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

## Dataset attribution

This project uses the **MotionSense** dataset by Mohammad Malekzadeh, Richard G. Clegg, Andrea Cavallaro and Hamed Haddadi: [github.com/mmalekzadeh/motion-sense](https://github.com/mmalekzadeh/motion-sense). The dataset is released under the MIT License. It is not included in this repository: `data/prepare_dataset.py` downloads it from the original source.

> M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi. *Mobile Sensor Data Anonymization.* Proceedings of the International Conference on Internet of Things Design and Implementation (IoTDI '19), 2019.

## License

MIT, see [LICENSE](LICENSE). MotionSense keeps its own MIT license and copyright.
