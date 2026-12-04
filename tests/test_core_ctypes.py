"""FFI contract tests for the federative_har C99 core library.

Validates ABI signatures, the 31-feature 6-axis IMU extractor against an
independent NumPy reference, numerical stability, determinism, and training on
real MotionSense feature windows.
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
IN_DIM = 31
MAG_DIM = 16
HID_DIM = 64
OUT_DIM = 6
WEIGHTS_COUNT = 2438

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

    lib.fh_extract_features_imu.argtypes = [F32_IN, F32_IN, F32_OUT, ctypes.c_int]
    lib.fh_extract_features_imu.restype = None

    lib.fh_preprocess_imu_window.argtypes = [F32_IN, F32_IN, F32_OUT, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.fh_preprocess_imu_window.restype = None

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


def reference_mag_features(mag: np.ndarray) -> np.ndarray:
    """Independent float64 NumPy implementation of the 16 magnitude features."""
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


def _autocorr(x: np.ndarray, lag: int) -> float:
    d = x - x.mean()
    var = np.mean(d**2)
    if len(x) <= lag or var < 1e-12:
        return 0.0
    return float(np.sum(d[: len(x) - lag] * d[lag:]) / (len(x) * var))


def reference_imu_features(accel: np.ndarray, gyro: np.ndarray) -> np.ndarray:
    """Independent float64 NumPy implementation of all 31 IMU features."""
    a = accel.astype(np.float32)
    g = gyro.astype(np.float32)
    a_mag = np.sqrt(np.sum(a * a, axis=1, dtype=np.float32)).astype(np.float32)
    w = np.sqrt(np.sum(g * g, axis=1, dtype=np.float32)).astype(np.float64)

    m = a.astype(np.float64).mean(axis=0)
    grav = m / (np.linalg.norm(m) + 1e-8)

    mu = w.mean()
    gyro_feats = [
        mu,
        np.sqrt(np.mean((w - mu) ** 2) + 1e-8),
        np.sqrt(np.mean(w**2)),
        w.max(),
        w.max() - w.min(),
        np.mean(np.abs(np.diff(w))),
        np.mean((w[:-1] - mu) * (w[1:] - mu) < 0),
        np.mean(w**2),
        _autocorr(w, 25),
        *np.sqrt(np.mean(g.astype(np.float64) ** 2, axis=0)),
    ]
    return np.concatenate([reference_mag_features(a_mag), grav, gyro_feats])


def c_mag_features(har_lib, mag: np.ndarray) -> np.ndarray:
    out = np.empty(MAG_DIM, dtype=np.float32)
    har_lib.fh_extract_features_mag(np.ascontiguousarray(mag, dtype=np.float32), out, len(mag))
    return out


def c_imu_features(har_lib, accel: np.ndarray, gyro: np.ndarray) -> np.ndarray:
    out = np.empty(IN_DIM, dtype=np.float32)
    har_lib.fh_extract_features_imu(
        np.ascontiguousarray(accel, dtype=np.float32).ravel(),
        np.ascontiguousarray(gyro, dtype=np.float32).ravel(),
        out,
        len(accel),
    )
    return out


def synthetic_imu(rng: np.random.Generator, gravity=(0.0, 1.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """A gait-like accel window around `gravity` (g) and a gyro window (rad/s)."""
    t = np.arange(WINDOW_LEN) / 50.0
    freq = rng.uniform(0.8, 3.0)
    phase = rng.uniform(0, 6.28)
    accel = np.tile(np.asarray(gravity, dtype=np.float64), (WINDOW_LEN, 1))
    accel += rng.uniform(0.0, 0.5) * np.sin(2 * np.pi * freq * t + phase)[:, None] * rng.normal(size=3)
    accel += rng.normal(0, 0.03, (WINDOW_LEN, 3))
    gyro = rng.uniform(0.0, 2.0) * np.sin(2 * np.pi * freq * t + phase + 1.0)[:, None] * rng.normal(size=3)
    gyro += rng.normal(0, 0.05, (WINDOW_LEN, 3))
    return accel.astype(np.float32), gyro.astype(np.float32)


def test_dimensions(har_lib):
    assert har_lib.fh_window_len() == WINDOW_LEN
    assert har_lib.fh_feature_dim() == IN_DIM
    assert har_lib.fh_weights_len(IN_DIM, HID_DIM, OUT_DIM) == WEIGHTS_COUNT
    assert WEIGHTS_COUNT * 4 == 9752
    assert har_lib.fh_weights_len(4, 3, 2) == 23


def test_imu_features_match_numpy_reference(har_lib):
    """All 31 C features equal a float64 NumPy reference on gait-like windows."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        g = rng.normal(size=3)
        accel, gyro = synthetic_imu(rng, gravity=g / np.linalg.norm(g))
        np.testing.assert_allclose(
            c_imu_features(har_lib, accel, gyro), reference_imu_features(accel, gyro), rtol=1e-4, atol=1e-5
        )


def test_preprocess_imu_window_equals_scale_then_extract(har_lib):
    rng = np.random.default_rng(42)
    accel_g, gyro = synthetic_imu(rng, gravity=(0.3, -0.9, 0.2))
    scale = np.float32(-1.0 / 9.80665)
    raw_accel = (accel_g / scale).astype(np.float32)

    out = np.empty(IN_DIM, dtype=np.float32)
    har_lib.fh_preprocess_imu_window(raw_accel.ravel(), gyro.ravel(), out, WINDOW_LEN, scale, 1.0)
    np.testing.assert_allclose(out, c_imu_features(har_lib, raw_accel * scale, gyro), rtol=1e-5, atol=1e-6)
    # A negative accel scale (Android -> iOS convention) restores the original gravity direction.
    np.testing.assert_allclose(out[16:19], np.asarray([0.3, -0.9, 0.2]) / np.linalg.norm([0.3, -0.9, 0.2]), atol=0.05)


def test_gravity_projection_separates_tilt(har_lib):
    """Upright [0, 1, 0] and tilted [0.7, 0.7, 0] differ only in features 16..18."""
    gyro = np.zeros((WINDOW_LEN, 3), dtype=np.float32)
    upright = np.tile(np.float32([0.0, 1.0, 0.0]), (WINDOW_LEN, 1))
    tilted = np.tile(np.float32([0.7, 0.7, 0.0]), (WINDOW_LEN, 1))
    fu = c_imu_features(har_lib, upright, gyro)
    ft = c_imu_features(har_lib, tilted, gyro)
    np.testing.assert_allclose(fu[16:19], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(ft[16:19], [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-5)
    assert np.linalg.norm(fu[16:19] - ft[16:19]) > 0.7
    np.testing.assert_array_equal(fu[19:], ft[19:])


def test_gyro_features_respond_to_rotation(har_lib):
    rng = np.random.default_rng(3)
    accel, _ = synthetic_imu(rng)
    still = c_imu_features(har_lib, accel, np.zeros((WINDOW_LEN, 3), dtype=np.float32))
    spin = np.tile(np.float32([0.0, 0.0, 1.5]), (WINDOW_LEN, 1))
    turning = c_imu_features(har_lib, accel, spin)
    np.testing.assert_array_equal(still[:19], turning[:19])
    assert np.all(np.abs(still[19:]) < 1e-3)
    assert turning[19] == pytest.approx(1.5, abs=1e-6)
    assert turning[26] == pytest.approx(2.25, abs=1e-5)
    np.testing.assert_allclose(turning[28:31], [0.0, 0.0, 1.5], atol=1e-6)


def test_mag_features_match_numpy_reference(har_lib):
    rng = np.random.default_rng(11)
    t = np.arange(WINDOW_LEN) / 50.0
    for _ in range(10):
        mag = 1.0 + rng.uniform(0, 0.8) * np.sin(2 * np.pi * rng.uniform(0.8, 3.0) * t) + rng.normal(0, 0.05, WINDOW_LEN)
        mag = mag.astype(np.float32)
        np.testing.assert_allclose(c_mag_features(har_lib, mag), reference_mag_features(mag), rtol=1e-4, atol=1e-5)


def test_shift_invariance(har_lib):
    """Circularly shifting a periodic magnitude signal leaves amplitude statistics unchanged.

    Mean-crossing rate may change by one crossing (1/127) and the lag-1/lag-25
    autocorrelations by a bounded amount, since the window is not circular.
    """
    base = (1.0 + 0.4 * np.sin(2 * np.pi * np.arange(WINDOW_LEN) / 32.0)).astype(np.float32)
    tol = np.full(MAG_DIM, 2e-3)
    tol[12] = 1.0 / 127 + 1e-4
    tol[14] = 0.03
    tol[15] = 0.10
    ref = c_mag_features(har_lib, base)
    for shift in range(1, 32):
        diff = np.abs(c_mag_features(har_lib, np.roll(base, -shift)) - ref)
        assert np.all(diff <= tol), f"shift {shift}: {diff}"


@pytest.mark.parametrize("level", [0.0, 1.0, -2.5])
def test_constant_imu_input_is_finite(har_lib, level):
    accel = np.full((WINDOW_LEN, 3), level, dtype=np.float32)
    f = c_imu_features(har_lib, accel, np.zeros((WINDOW_LEN, 3), dtype=np.float32))
    assert np.all(np.isfinite(f))
    assert f[14] == 0.0 and f[15] == 0.0
    assert np.all(np.abs(f[19:]) < 1e-3)
    if level == 0.0:
        np.testing.assert_array_equal(f[16:19], 0.0)
    else:
        np.testing.assert_allclose(f[16:19], np.sign(level) / np.sqrt(3.0), atol=1e-6)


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

    accel, gyro = synthetic_imu(np.random.default_rng(5))
    assert np.array_equal(c_imu_features(har_lib, accel, gyro), c_imu_features(har_lib, accel, gyro))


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
