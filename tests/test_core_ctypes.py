"""FFI contract tests for the federative_har C99 core library.

Validates ABI signatures, the 16-feature extractor against an independent
NumPy reference, numerical stability, determinism, and training on real
MotionSense feature windows.
"""

import ctypes
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "core"
BUILD_DIR = CORE_DIR / "build"

WINDOW_LEN = 128
IN_DIM = 16
HID_DIM = 64
OUT_DIM = 6
WEIGHTS_COUNT = 1478

F32_IN = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
F32_OUT = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS, WRITEABLE")


def get_shared_lib_path() -> Path:
    system = platform.system().lower()
    if system == "windows":
        lib_name = "federative_har.dll"
    elif system == "darwin":
        lib_name = "libfederative_har.dylib"
    else:
        lib_name = "libfederative_har.so"

    lib_path = BUILD_DIR / lib_name
    if not lib_path.exists():
        subprocess.run([sys.executable, str(CORE_DIR / "build.py")], check=True)

    assert lib_path.exists(), f"Shared library not found at {lib_path}"
    return lib_path


@pytest.fixture(scope="session")
def har_lib():
    """Load and bind ctypes function signatures for federative_har."""
    lib = ctypes.CDLL(str(get_shared_lib_path()))

    lib.fh_weights_len.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.fh_weights_len.restype = ctypes.c_int

    lib.fh_window_len.argtypes = []
    lib.fh_window_len.restype = ctypes.c_int
    lib.fh_feature_dim.argtypes = []
    lib.fh_feature_dim.restype = ctypes.c_int

    lib.fh_init_weights.argtypes = [F32_OUT, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    lib.fh_init_weights.restype = None

    lib.fh_extract_features_mag.argtypes = [F32_IN, F32_OUT, ctypes.c_int]
    lib.fh_extract_features_mag.restype = None

    lib.fh_preprocess_window.argtypes = [F32_IN, F32_OUT, ctypes.c_int, ctypes.c_float]
    lib.fh_preprocess_window.restype = None

    lib.fh_predict.argtypes = [F32_IN, F32_IN, F32_OUT, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.fh_predict.restype = None

    lib.fh_train_batch.argtypes = [
        F32_OUT,
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.fh_train_batch.restype = ctypes.c_float
    return lib


def reference_features(mag: np.ndarray) -> np.ndarray:
    """Independent float64 NumPy implementation of the 16 window features."""
    x = mag.astype(np.float64)
    n = len(x)
    mu = x.mean()
    d = x - mu
    var = np.mean(d**2)
    sigma = np.sqrt(var + 1e-8)
    diff = np.diff(x)

    def autocorr(lag: int) -> float:
        if n <= lag or var < 1e-12:
            return 0.0
        return float(np.sum(d[: n - lag] * d[lag:]) / (n * var))

    return np.array(
        [
            mu,
            sigma,
            np.sqrt(np.mean(x**2)),
            x.min(),
            x.max(),
            x.max() - x.min(),
            np.mean(np.abs(d)),
            0.2 * np.clip(np.mean((d / sigma) ** 3), -10, 10),
            0.1 * np.clip(np.mean((d / sigma) ** 4) - 3.0, -10, 20),
            np.mean(np.abs(diff)),
            np.max(np.abs(diff)),
            np.sqrt(np.mean(diff**2)),
            np.mean(d[:-1] * d[1:] < 0),
            np.mean((x - 1.0) ** 2),
            autocorr(1),
            autocorr(25),
        ]
    )


def c_features(har_lib, mag: np.ndarray) -> np.ndarray:
    out = np.empty(IN_DIM, dtype=np.float32)
    har_lib.fh_extract_features_mag(np.ascontiguousarray(mag, dtype=np.float32), out, len(mag))
    return out


def test_dimensions(har_lib):
    assert har_lib.fh_window_len() == WINDOW_LEN
    assert har_lib.fh_feature_dim() == IN_DIM
    assert har_lib.fh_weights_len(IN_DIM, HID_DIM, OUT_DIM) == WEIGHTS_COUNT
    assert WEIGHTS_COUNT * 4 == 5912
    assert har_lib.fh_weights_len(4, 3, 2) == 23


def test_extract_features_matches_numpy_reference(har_lib):
    """C features equal a float64 NumPy reference on realistic gait windows."""
    rng = np.random.default_rng(7)
    t = np.arange(WINDOW_LEN) / 50.0
    for _ in range(20):
        freq = rng.uniform(0.8, 3.0)
        amp = rng.uniform(0.0, 0.8)
        mag = 1.0 + amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28))
        mag += rng.normal(0, 0.05, WINDOW_LEN)
        mag = mag.astype(np.float32)
        np.testing.assert_allclose(c_features(har_lib, mag), reference_features(mag), rtol=1e-4, atol=1e-5)


def test_preprocess_window_equals_magnitude_then_extract(har_lib):
    rng = np.random.default_rng(42)
    raw = rng.normal(loc=0.0, scale=9.8, size=(WINDOW_LEN, 3)).astype(np.float32)
    scale_to_g = 1.0 / 9.80665

    out = np.empty(IN_DIM, dtype=np.float32)
    har_lib.fh_preprocess_window(raw.flatten(), out, WINDOW_LEN, scale_to_g)

    mag = np.linalg.norm(raw * np.float32(scale_to_g), axis=-1).astype(np.float32)
    np.testing.assert_allclose(out, reference_features(mag), rtol=1e-4, atol=1e-5)


def test_shift_invariance(har_lib):
    """Circularly shifting a periodic signal leaves amplitude statistics unchanged.

    Mean-crossing rate may change by one crossing (1/127) and the lag-1/lag-25
    autocorrelations by a bounded amount, since the window is not circular.
    """
    base = (1.0 + 0.4 * np.sin(2 * np.pi * np.arange(WINDOW_LEN) / 32.0)).astype(np.float32)
    tol = np.full(IN_DIM, 2e-3)
    tol[12] = 1.0 / 127 + 1e-4
    tol[14] = 0.03
    tol[15] = 0.10
    ref = c_features(har_lib, base)
    for shift in range(1, 32):
        diff = np.abs(c_features(har_lib, np.roll(base, -shift)) - ref)
        assert np.all(diff <= tol), f"shift {shift}: {diff}"


@pytest.mark.parametrize("level", [0.0, 1.0, 2.5])
def test_constant_signal_is_finite(har_lib, level):
    f = c_features(har_lib, np.full(WINDOW_LEN, level, dtype=np.float32))
    assert np.all(np.isfinite(f))
    assert f[0] == pytest.approx(level, abs=1e-6)
    assert f[14] == 0.0 and f[15] == 0.0


def test_predict_softmax_sum_and_shapes(har_lib):
    weights = np.empty(WEIGHTS_COUNT, dtype=np.float32)
    har_lib.fh_init_weights(weights, IN_DIM, HID_DIM, OUT_DIM, 42)

    probs = np.empty(OUT_DIM, dtype=np.float32)
    har_lib.fh_predict(weights, np.ones(IN_DIM, dtype=np.float32), probs, IN_DIM, HID_DIM, OUT_DIM)

    assert np.all(probs >= 0.0)
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert np.all(np.isfinite(probs))


@pytest.mark.parametrize("value", [100.0, -100.0, 0.0])
def test_predict_extreme_inputs(har_lib, value):
    """Softmax stays finite and normalized for extreme feature values."""
    weights = np.empty(WEIGHTS_COUNT, dtype=np.float32)
    har_lib.fh_init_weights(weights, IN_DIM, HID_DIM, OUT_DIM, 42)

    probs = np.empty(OUT_DIM, dtype=np.float32)
    har_lib.fh_predict(weights, np.full(IN_DIM, value, dtype=np.float32), probs, IN_DIM, HID_DIM, OUT_DIM)
    assert np.all(np.isfinite(probs))
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)


def test_determinism_ctypes(har_lib):
    w1 = np.empty(WEIGHTS_COUNT, dtype=np.float32)
    w2 = np.empty(WEIGHTS_COUNT, dtype=np.float32)
    har_lib.fh_init_weights(w1, IN_DIM, HID_DIM, OUT_DIM, 999)
    har_lib.fh_init_weights(w2, IN_DIM, HID_DIM, OUT_DIM, 999)
    assert np.array_equal(w1, w2)


def test_real_training_step(har_lib):
    """Loss decreases when training on real MotionSense feature windows."""
    data_path = REPO_ROOT / "data" / "processed" / "centralized_train.npz"
    if not data_path.exists():
        pytest.skip("data/processed/centralized_train.npz missing (run data/prepare_dataset.py)")

    data = np.load(data_path)
    if data["X"].shape[1] != IN_DIM:
        pytest.skip(f"dataset has {data['X'].shape[1]} features, expected {IN_DIM} (regenerate it)")

    X_train = np.ascontiguousarray(data["X"][:64], dtype=np.float32)
    y_train = np.ascontiguousarray(data["y"][:64], dtype=np.int32)

    weights = np.empty(WEIGHTS_COUNT, dtype=np.float32)
    har_lib.fh_init_weights(weights, IN_DIM, HID_DIM, OUT_DIM, 42)

    losses = [
        har_lib.fh_train_batch(weights, X_train, y_train, len(y_train), IN_DIM, HID_DIM, OUT_DIM, 0.1)
        for _ in range(20)
    ]
    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
