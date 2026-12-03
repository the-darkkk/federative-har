# Clients (`client/`)

Two federated learning clients talk to the FastAPI server (`server/`, port `8000`):

| Client | Platform | Data sources |
|---|---|---|
| [`dummy/`](dummy/) | Desktop Python | `.npz` shards only |
| [`flutter_app/`](flutter_app/) | Android (ARM64) | `.npz` shards and live 50 Hz accelerometer |

Both clients compile the same C99 source, [`core/federative_har.c`](../core/federative_har.c). Feature extraction, prediction and training (`fh_train_batch`) therefore run the same math on a PC and on a phone, so the server can average weights from either client.

- The dummy client loads `core/build/federative_har.dll` / `libfederative_har.so` with `ctypes`.
- The Flutter app compiles `core/federative_har.c` into `libfederative_har.so` with the NDK through [`flutter_app/native/CMakeLists.txt`](flutter_app/native/CMakeLists.txt), and calls it with `dart:ffi`.

One federated round runs like this:

1. The client downloads the latest global weights: `GET /api/v1/model/latest` and `GET /api/v1/model/latest/weights`.
2. It trains locally.
3. It submits the new weights: `POST /api/v1/model/submit`.

The server runs FedAvg once `MIN_CLIENTS` submissions arrive (default `3`), or when `ROUND_TIMEOUT_SEC` runs out (default `30`). See [`server/README.md`](../server/README.md).

## From sensor stream to model input

The model doesn't see raw samples. It sees 16 numbers that summarise a 2.56 s window:

```
50 Hz accelerometer (x, y, z) --> 128-sample window --> a_mag = sqrt(x^2 + y^2 + z^2) in g --> 16 features --> MLP 16 -> 64 -> 6
                                                       \------------ inside libfederative_har.so -----------/
```

- **On the phone:** the app keeps a buffer of the last 128 samples. Every 32 samples (0.64 s) it calls `fh_preprocess_window`, which computes the magnitudes and passes them to `fh_extract_features_mag`. The 16 features include mean, std, min and max, jerk, mean-crossing rate and lag-1 / lag-25 autocorrelation; the full list is in [`core/README.md`](../core/README.md).
- **In the dataset:** `data/prepare_dataset.py` runs every MotionSense window through the same `fh_extract_features_mag`. That's why the `.npz` shards have shape `[N, 16]`. Features from the dataset and from the phone path are bit-identical for the same window.
- **Monitor tab:** it still shows the raw `X`, `Y`, `Z` (m/s²) and `|a|` (g) readings. Only inference and the replay buffer use the 16-float feature vectors.

The model has **1478 `float32` weights, which is 5912 bytes**.

## Dataset format

Both clients read the same NumPy `.npz` files:

- `X`: `float32 [N, 16]`. One row holds the 16 features of one 2.56 s window.
- `y`: `int32 [N]` (`int64` is also accepted). The class labels are:
  - `0` Downstairs
  - `1` Upstairs
  - `2` Walking
  - `3` Jogging
  - `4` Sitting
  - `5` Standing

Shards from before this change have shape `[N, 128]` and are rejected with a message asking you to regenerate them. To generate the shards, run `python data/prepare_dataset.py` (see [`data/README.md`](../data/README.md)). It writes these files:

```
data/processed/iid/client_{0..9}.npz
data/processed/non_iid/client_{0..9}.npz
data/processed/global_test.npz
data/processed/centralized_train.npz
```

## Start the server

Run these commands from the repo root:

```bash
pip install -r requirements.txt
python core/build.py                 # C core for the server and the dummy client
python data/prepare_dataset.py       # [N, 16] shards
python server/pretrain.py            # baseline v0 -> server/storage/pretrained_v0.bin
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

- Use `--host 0.0.0.0` so that phones on the same network can reach the server. Interactive API docs are at `http://localhost:8000/docs`.
- If you're upgrading from the old 128-input model, reset the server state first (see [`server/README.md`](../server/README.md#2-resetting-state)). Otherwise the server refuses to start.

## Pretrained v0 and fine-tuning

1. The server starts from a pretrained baseline, `v0`, at about 73% accuracy on the held-out test subjects, instead of random weights (about 26%).
2. Clients sync `v0` and fine-tune it:
   - Dummy clients and the app's **Dataset (.npz)** mode train on full shards (5 epochs, learning rate 0.05).
   - The app's **Live Sensor** mode fine-tunes gently on your own labelled recordings (2 epochs, learning rate 0.005). This adapts the model to how you move without erasing what the global model knows.
3. FedAvg merges the updates into `v1`, `v2`, and so on. The **History** tab shows accuracy and loss for each version.

Starting from a strong `v0`, one round won't always raise test accuracy: it usually stays within about 1–2 points. Sitting and Standing remain the hardest classes to tell apart, because their magnitude signals are almost the same.

---

## `client/dummy`: Python reference client

### Prerequisites

- Python 3.10+ with `numpy` and `httpx` (both are in the root `requirements.txt`).
- `gcc` on `PATH` (on Windows, MinGW-w64). On its first run the client builds the core library with `core/build.py` if `core/build/` has no library yet. You can also build it yourself:

  ```bash
  python core/build.py
  ```

### Configuration

The defaults are constants at the top of [`dummy/dummy_client.py`](dummy/dummy_client.py), and each one has a command-line flag:

| Constant | Default | Flag |
|---|---|---|
| `SERVER_URL` | `http://127.0.0.1:8000` | `--server` |
| `DATASET_PATH` | `data/processed/non_iid/client_0.npz` | `--dataset` |
| `CLIENT_ID` | `dummy_client_0` | `--client-id` |
| `LOCAL_EPOCHS` | `5` | `--epochs` |
| `BATCH_SIZE` | `32` | `--batch-size` |
| `LEARNING_RATE` | `0.05` | `--lr` |
| `ROUNDS` | `1` | `--rounds` |

### Run a single client

Run from the repo root:

```bash
python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_0.npz --client-id dummy_client_0
```

With the default `MIN_CLIENTS=3`, one client on its own aggregates only after `ROUND_TIMEOUT_SEC` runs out.

### Run several clients (one full round)

In Bash:

```bash
for i in 0 1 2; do
  python client/dummy/dummy_client.py \
    --dataset data/processed/non_iid/client_$i.npz \
    --client-id dummy_client_$i --rounds 3 &
done
wait
```

In PowerShell:

```powershell
0..2 | ForEach-Object {
  Start-Process python -ArgumentList "client/dummy/dummy_client.py --dataset data/processed/non_iid/client_$_.npz --client-id dummy_client_$_ --rounds 3"
}
```

With `--rounds N > 1`, each client waits for the server to aggregate before it starts the next round. To check the results:

- `GET /api/v1/model/latest` shows `version`, `participants_count` and `val_accuracy`.
- `GET /api/v1/telemetry` shows the metrics of each submission.

---

## `client/flutter_app`: Android client

The app has four tabs:

- **Monitor** shows inference on live sensor data or on a chosen `.npz` window, a step counter, and a match/mismatch check against the ground truth during dataset playback.
- **Train MVP** trains on the device, using a `.npz` shard or captured live windows, and then submits the weights.
- **Logs & Server** holds the server URL, the theme switch, the current round status and the communication log.
- **History** lists every global model version from `v0` to the newest one, with a chart of validation accuracy. Each version shows its accuracy, average loss, number of clients and samples, SHA-256 prefix and creation time, and the model loaded on the phone is marked **Active**. The data comes from `GET /api/v1/models/history`. Pull down or tap refresh to reload it.

### Prerequisites

- Flutter SDK (Dart `^3.14`).
- Android SDK with `compileSdk 36` and `targetSdk 36`. The minimum device version is `minSdk 29` (Android 10).
- Android NDK and CMake `3.10.2+`. Install both from Android Studio: SDK Manager > SDK Tools > *NDK (Side by side)* and *CMake*. The NDK version comes from `flutter.ndkVersion`.
- An ARM64 Android phone with USB debugging enabled, or another way to copy an APK onto it.

Check the toolchain:

```bash
flutter doctor
```

### Build

```bash
cd client/flutter_app
flutter pub get
flutter build apk --debug --target-platform android-arm64
```

The build writes the APK to:

```
client/flutter_app/build/app/outputs/flutter-apk/app-debug.apk
```

To install it over USB:

```bash
adb install -r build/app/outputs/flutter-apk/app-debug.apk
```

Or run it on the device straight from the source: `flutter run`.

### Load `.npz` shards onto the phone

1. Copy the shards to the phone's Downloads folder, either over USB with `adb` as shown below or by any other file transfer (cable, cloud drive, messenger):

   ```bash
   adb push data/processed/non_iid/client_0.npz /sdcard/Download/
   adb push data/processed/global_test.npz /sdcard/Download/
   ```

2. In the app, tap **Import .npz**. The button is on the **Train MVP** tab, and on the **Monitor** tab under **Dataset (.npz)**. Then pick one or more files.
3. The app checks each file's shape and copies it into its own storage (`<app documents>/datasets/`). Imported shards show up in both tabs' dataset menus.

Shards imported before the 16-feature change have shape `[N, 128]`. The app skips them, writes a line to the log, and no longer lists them. Run `python data/prepare_dataset.py` again, push the new files to the phone, and import them again. A new file with the same name (for example `client_0.npz`) replaces the old one.

### Connect to the local server over Wi-Fi

1. Put the PC and the phone on the same Wi-Fi network.
2. Start the server with `--host 0.0.0.0` (see [Start the server](#start-the-server)).
3. Find the PC's LAN IP. On Windows, run `ipconfig` and look for the IPv4 address. On Linux or macOS, run `ip addr` or `ifconfig`.
4. Allow inbound TCP `8000` through the PC firewall. On Windows, run this in an admin PowerShell:

   ```powershell
   New-NetFirewallRule -DisplayName "federative-har 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
   ```

5. In the app, open **Logs & Server**, enter `http://<PC-IP>:8000` and tap **Connect & Sync**. The model chip should change to the server version.

The app allows plain HTTP (`usesCleartextTraffic="true"`), so no TLS setup is needed on the LAN. To check that the phone can reach the server, open `http://<PC-IP>:8000/docs` in the phone's browser.

### Live sensor fine-tuning

On **Train MVP**, select **Live Sensor**, pick an activity and tap **Record 20 Windows**.

1. A 3-second countdown starts, with a short vibration each second. Use it to put the phone in your pocket and start the activity. Tap **Cancel** to stop the countdown before anything is recorded.
2. A stronger vibration marks the start of recording. Keep doing the activity for about 15 s.
3. A strong vibration marks the end, both when all 20 windows are recorded and when you tap **Stop**.

You need recordings of at least 2 different activities before **Train & Submit Weights** is enabled. Training on a single class makes the model forget the others.

- Each class keeps its 30 newest windows.
- **Clear Buffer** empties all classes.
- Switching the source applies a preset, and you can still change both values afterwards:

| Source | Epochs | Learning rate |
|---|---|---|
| Dataset | 5 | 0.05 |
| Live | 2 | 0.005 |

The live preset is gentler, so the model adapts to you without losing the global model's knowledge.

### Mixed rounds

Phones and dummy clients can take part in the same round. With the default `MIN_CLIENTS=3`:

1. Sync the phone (**Connect & Sync**) so it is on the current version.
2. Start two dummy clients:

   ```bash
   python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_0.npz --client-id dummy_client_0 &
   python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_1.npz --client-id dummy_client_1 &
   ```

3. On the phone, press **Train & Submit Weights**, using either an imported shard or the live replay buffer.

The third submission triggers FedAvg. The phone's round banner shows `1/3`, then `2/3`, and the phone downloads the new version automatically. The 30 s timeout also aggregates a round that has fewer than 3 updates.
