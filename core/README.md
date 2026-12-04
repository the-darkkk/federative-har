# Federative HAR Compute Core (`core/`)

`core/` is a deterministic C99 library with no dependencies. It contains all the HAR math: feature extraction, inference and SGD training. Every part of the project compiles this same file, `federative_har.c`, so the server, the data pipeline, the Python dummy client and the Android app all compute features and gradients the same way.

## Pipeline

```
accelerometer [128 x (ax, ay, az)] (g)  --+
                                          +-->  f[31]  -->  31 -> 64 -> 6  -->  softmax (6 classes)
gyroscope     [128 x (wx, wy, wz)] (rad/s) -+
         fh_preprocess_imu_window / fh_extract_features_imu      fh_predict / fh_train_batch
```

- A window is `FH_WINDOW_LEN = 128` synchronized samples of both sensors, which is 2.56 s at 50 Hz.
- Features 0–15 describe the accelerometer magnitude `|a|`, which doesn't depend on how the phone is held.
- Features 16–18 are the direction of gravity in the phone's frame. They capture how the phone is tilted, which is what separates Sitting (thigh horizontal) from Standing (thigh vertical).
- Features 19–30 describe rotation from the gyroscope.
- The dataset pipeline (`data/prepare_dataset.py`) calls `fh_extract_features_imu` on windows already in g and rad/s, while the phone calls `fh_preprocess_imu_window` on raw sensor values with scale factors. Both use the same extractor, so training data and live windows get identical features.

### Accelerometer sign convention

MotionSense was recorded on iPhones. iOS reports the gravity vector itself (a phone lying face up reads `z = -1 g`). Android reports the opposite (`z = +9.81 m/s²`). Android callers therefore pass `accel_scale_to_g = -1 / 9.80665` so that features 16–18 match the dataset. The magnitude and gyroscope features don't depend on this sign. Both platforms report gyroscope rotation with the same sign.

### Features 0–15: accelerometer magnitude (`FH_MAG_FEATURE_DIM = 16`)

`x` is the 128 magnitude samples `|a|`, `mu` is their mean, `var` is the population variance and `d_i = x_{i+1} - x_i`.

| # | Feature | Definition |
|---|---|---|
| 0 | Mean | `mu` |
| 1 | Standard deviation | `sigma = sqrt(var + 1e-8)` |
| 2 | RMS | `sqrt(mean(x^2))` |
| 3 | Minimum | `min(x)` |
| 4 | Maximum | `max(x)` |
| 5 | Range | `max - min` |
| 6 | Mean absolute deviation | `mean(abs(x - mu))` |
| 7 | Skewness, scaled | `0.2 * clamp(E[((x - mu) / sigma)^3], -10, 10)` |
| 8 | Excess kurtosis, scaled | `0.1 * clamp(E[((x - mu) / sigma)^4] - 3, -10, 20)` |
| 9 | Mean absolute difference (jerk) | `mean(abs(d))` |
| 10 | Maximum absolute difference | `max(abs(d))` |
| 11 | RMS of differences | `sqrt(mean(d^2))` |
| 12 | Mean-crossing rate | fraction of the 127 adjacent pairs where `(x_i - mu) * (x_{i+1} - mu) < 0` |
| 13 | Energy around 1 g | `mean((x - 1)^2)` |
| 14 | Lag-1 autocorrelation | `sum (x_i - mu)(x_{i+1} - mu) / (N * var)` |
| 15 | Lag-25 autocorrelation (0.5 s, step cadence) | `sum (x_i - mu)(x_{i+25} - mu) / (N * var)` |

### Features 16–18: gravity direction

`m = (mean(ax), mean(ay), mean(az))` over the window, output as `m / (|m| + 1e-8)`. Each value is in `[-1, 1]`. Zero input gives `0, 0, 0`.

### Features 19–30: gyroscope

`w` is `|w| = sqrt(wx^2 + wy^2 + wz^2)` in rad/s, with `mu`, `var` and `d_i` defined as above.

| # | Feature | Definition |
|---|---|---|
| 19 | Mean | `mu` |
| 20 | Standard deviation | `sqrt(var + 1e-8)` |
| 21 | RMS | `sqrt(mean(w^2))` |
| 22 | Maximum | `max(w)` |
| 23 | Range | `max - min` |
| 24 | Mean absolute difference | `mean(abs(d))` |
| 25 | Mean-crossing rate | as feature 12 |
| 26 | Rotational energy | `mean(w^2)` |
| 27 | Lag-25 autocorrelation | as feature 15 |
| 28–30 | RMS of each axis | `sqrt(mean(wx^2))`, `sqrt(mean(wy^2))`, `sqrt(mean(wz^2))` |

### Numerics

The skewness and kurtosis are scaled so that all features land in a similar range without any normalisation step.

Sums are accumulated in `double`. A constant signal (`var` close to 0) still gives finite values, with both autocorrelations set to `0`.

`#pragma STDC FP_CONTRACT OFF` stops the compiler from fusing `a*b+c` into one instruction. Without it, the NDK's clang would round differently from desktop GCC.

**Shift invariance.** For a periodic magnitude signal shifted in time, features 0–11 and 13 stay the same to within about `1e-3`. Three features can still move a little, because the window is a fixed 128-sample stretch, not a loop:

- **Mean-crossing rate (12):** can change by one crossing, `1/127`.
- **Lag-1 autocorrelation (14):** can change by up to about `0.02`.
- **Lag-25 autocorrelation (15):** can change by up to about `0.08`.

## C ABI

All functions use C linkage and are exported (`__declspec(dllexport)` on Windows, default visibility elsewhere).

| Function | Description |
|---|---|
| `int fh_window_len(void)` | Returns `128`. |
| `int fh_feature_dim(void)` | Returns `31`. Lets FFI callers ask for the input size instead of hardcoding it. |
| `void fh_extract_features_imu(const float* accel_g, const float* gyro_rads, float* out, int window_len)` | Takes interleaved `[x0, y0, z0, x1, ...]` accelerometer (g) and gyroscope (rad/s) windows, `3 * window_len` floats each, and writes 31 features to `out`. |
| `void fh_preprocess_imu_window(const float* raw_accel, const float* raw_gyro, float* out, int window_len, float accel_scale_to_g, float gyro_scale_to_rads)` | Multiplies each sample by its scale factor, then calls `fh_extract_features_imu`. Use `-1 / 9.80665` and `1.0` on Android. It uses stack buffers up to 512 samples and allocates on the heap above that. |
| `void fh_extract_features_mag(const float* mag, float* out, int window_len)` | Writes only the 16 magnitude features (0–15). Used internally and by the tests. |
| `int fh_weights_len(int in, int hid, int out)` | Returns `in*hid + hid + hid*out + out`, which is `2438` for `31 -> 64 -> 6`. |
| `void fh_init_weights(float* w, int in, int hid, int out, unsigned seed)` | Deterministic He-uniform initialisation (LCG pseudo-random generator), with biases set to `0`. |
| `void fh_predict(const float* w, const float* features, float* probs, int in, int hid, int out)` | `Linear -> ReLU -> Linear -> softmax` (the softmax subtracts the maximum first for numerical stability). |
| `float fh_train_batch(float* w, const float* X, const int* y, int n, int in, int hid, int out, float lr)` | One mini-batch SGD step with cross-entropy loss. It updates `w` in place and returns the mean batch loss. |

## Model layout

The default model is `31 -> 64 -> 6`, which is **2438 `float32` values = 9752 bytes**. The values are stored in one flat array, and the server exchanges weights in this format:

| Block | Shape (row-major) | Offset | Floats |
|---|---|---|---|
| `W1` | `[64, 31]` | `0` | `1984` |
| `b1` | `[64]` | `1984` | `64` |
| `W2` | `[6, 64]` | `2048` | `384` |
| `b2` | `[6]` | `2432` | `6` |

## Build and test

Run these from the repo root.

```bash
python core/build.py          # builds core/build/federative_har.dll (or the .so / .dylib for your OS)
python core/build.py --test   # also compiles and runs core/test_core.c
python -m pytest tests/test_core_ctypes.py -v
```

To compile by hand instead:

```bash
# Windows (MinGW / clang)
gcc -O3 -std=c99 -Wall -Wextra -shared -o core/build/federative_har.dll core/federative_har.c
# Linux
gcc -O3 -std=c99 -Wall -Wextra -fPIC -shared -o core/build/libfederative_har.so core/federative_har.c -lm
# macOS
gcc -O3 -std=c99 -Wall -Wextra -dynamiclib -o core/build/libfederative_har.dylib core/federative_har.c

# Native tests
gcc -O3 -std=c99 -Wall -Wextra -Icore -o core/build/test_core core/test_core.c core/federative_har.c -lm
./core/build/test_core
```

**Native tests (`test_core.c`).** These run in C:

- dimension constants (`31 -> 64 -> 6 = 2438`)
- the 16 magnitude features and the 12 gyroscope features against closed-form values
- gravity direction: upright `[0, 1, 0]` and tilted `[0.7, 0.7, 0]` give clearly different features
- shift invariance
- constant and all-zero input stays finite
- preprocess matching extract, on both the stack and the heap path
- deterministic features, initialisation and training
- gradients checked against finite differences
- an overfitting sanity check

**ctypes tests (`tests/test_core_ctypes.py`).** These call the library from Python:

- the ABI bindings
- an exact match against an independent float64 NumPy implementation of the features
- a training step on the real dataset

The Android app compiles the same `federative_har.c` with the NDK through `client/flutter_app/native/CMakeLists.txt`.
