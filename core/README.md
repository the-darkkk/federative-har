# Federative HAR Compute Core (`core/`)

`core/` is a deterministic C99 library with no dependencies. It contains all the HAR math: feature extraction, inference and SGD training. Every part of the project compiles this same file, `federative_har.c`, so the server, the data pipeline, the Python dummy client and the Android app all compute features and gradients the same way.

## Pipeline

```
raw accelerometer window      magnitude (g)            16 features        MLP              6 class probabilities
[128 x (x, y, z)]   --->   a_mag[128]   --->   f[16]   --->   16 -> 64 -> 6   --->   softmax
       fh_preprocess_window             fh_extract_features_mag          fh_predict / fh_train_batch
```

- A window is `FH_WINDOW_LEN = 128` samples, which is 2.56 s at 50 Hz.
- The vector magnitude `sqrt(x^2 + y^2 + z^2)` doesn't depend on how the phone is oriented, so the features don't either.
- The statistics describe the whole window. They don't depend on where a step falls inside it, so they're largely insensitive to phase shifts (see the note at the end of this section).
- The dataset pipeline (`data/prepare_dataset.py`) calls `fh_extract_features_mag` on precomputed magnitudes, while the phone calls `fh_preprocess_window` on raw samples. Both use the same extractor, so the training data and live sensor windows get identical features.

### The 16 features (`FH_FEATURE_DIM = 16`)

`x` is the 128 magnitude samples, `mu` is their mean, `var` is the population variance and `d_i = x_{i+1} - x_i`.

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

The skewness and kurtosis are scaled so that all features land in a similar range without any normalisation step.

Sums are accumulated in `double`. A constant signal (`var` close to 0) still gives finite values, with both autocorrelations set to `0`.

`#pragma STDC FP_CONTRACT OFF` stops the compiler from fusing `a*b+c` into one instruction. Without it, the NDK's clang would round differently from desktop GCC.

**Shift invariance.** For a periodic signal shifted in time, features 0–11 and 13 stay the same to within about `1e-3`. Three features can still move a little, because the window is a fixed 128-sample stretch, not a loop:

- **Mean-crossing rate (12):** can change by one crossing, `1/127`.
- **Lag-1 autocorrelation (14):** can change by up to about `0.02`.
- **Lag-25 autocorrelation (15):** can change by up to about `0.08`.

## C ABI

All functions use C linkage and are exported (`__declspec(dllexport)` on Windows, default visibility elsewhere).

| Function | Description |
|---|---|
| `int fh_window_len(void)` | Returns `128`. |
| `int fh_feature_dim(void)` | Returns `16`. Lets FFI callers ask for the input size instead of hardcoding it. |
| `void fh_extract_features_mag(const float* mag, float* out, int window_len)` | Takes `window_len` magnitudes in g and writes 16 features to `out`. |
| `void fh_preprocess_window(const float* raw_xyz, float* out, int window_len, float scale_to_g)` | Takes interleaved `[x0, y0, z0, x1, ...]`, computes `a_mag = sqrt(x^2 + y^2 + z^2) * scale_to_g` and writes 16 features to `out`. Use `scale_to_g = 1 / 9.80665` for m/s². It uses a stack buffer up to 512 samples and allocates on the heap above that. |
| `int fh_weights_len(int in, int hid, int out)` | Returns `in*hid + hid + hid*out + out`, which is `1478` for `16 -> 64 -> 6`. |
| `void fh_init_weights(float* w, int in, int hid, int out, unsigned seed)` | Deterministic He-uniform initialisation (LCG pseudo-random generator), with biases set to `0`. |
| `void fh_predict(const float* w, const float* features, float* probs, int in, int hid, int out)` | `Linear -> ReLU -> Linear -> softmax` (the softmax subtracts the maximum first for numerical stability). |
| `float fh_train_batch(float* w, const float* X, const int* y, int n, int in, int hid, int out, float lr)` | One mini-batch SGD step with cross-entropy loss. It updates `w` in place and returns the mean batch loss. |

## Model layout

The default model is `16 -> 64 -> 6`, which is **1478 `float32` values = 5912 bytes**. The values are stored in one flat array, and the server exchanges weights in this format:

| Block | Shape (row-major) | Offset | Floats |
|---|---|---|---|
| `W1` | `[64, 16]` | `0` | `1024` |
| `b1` | `[64]` | `1024` | `64` |
| `W2` | `[6, 64]` | `1088` | `384` |
| `b2` | `[6]` | `1472` | `6` |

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

- dimension constants
- all 16 features against their closed-form values
- shift invariance
- constant-signal stability
- preprocess matching extract, on both the stack and the heap path
- deterministic initialisation and training
- gradients checked against finite differences
- an overfitting sanity check

**ctypes tests (`tests/test_core_ctypes.py`).** These call the library from Python:

- the ABI bindings
- an exact match against an independent float64 NumPy implementation of the features
- a training step on the real dataset

The Android app compiles the same `federative_har.c` with the NDK through `client/flutter_app/native/CMakeLists.txt`.
