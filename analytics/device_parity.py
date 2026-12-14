"""Cross-platform parity check for training reports exported by the Android app.

A report (Settings -> Save Last Training JSON) records one on-device training
run. This module replays it on the PC with the same C99 core:

- finds the .npz shard by its SHA-256 in data/processed/,
- re-runs the same SGD (initial weights, epochs, learning rate, batch size and
  the LCG Fisher-Yates shuffle from the recorded seed),
- regenerates the 32 synthetic LCG IMU windows and preprocesses them,
- measures fh_train_batch / fh_predict latency the same way the phone does,

and reports max |delta| between x86-64 and arm64-v8a for the IMU features,
the predicted probabilities and the 2438 updated weights.
"""

import ctypes
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import common
from common import DATA_DIR, HID_DIM, IN_DIM, OUT_DIM

PARITY_WINDOWS, PARITY_SEED = 32, 42
LATENCY_SIZES, LATENCY_REPEATS = [32, 64, 128, 256], 15


class Lcg:
    """state = state * 1664525 + 1013904223 mod 2^32, as in the C core and the app."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next(self):
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return self.state

    def unit(self):
        return self.next() / 4294967296.0

    def shuffle(self, order):
        for i in range(len(order) - 1, 0, -1):
            j = self.next() % (i + 1)
            order[i], order[j] = order[j], order[i]


def parity_windows():
    """The app's ImuParityWindows: per window 384 accel values, then 384 gyro."""
    rng = Lcg(PARITY_SEED)
    n = 128 * 3
    accel, gyro = [], []
    for _ in range(PARITY_WINDOWS):
        accel.append(np.array([(rng.unit() - 0.5) * 4.0 for _ in range(n)], dtype=np.float32))
        gyro.append(np.array([(rng.unit() - 0.5) * 6.0 for _ in range(n)], dtype=np.float32))
    return accel, gyro


def parity_features():
    c = common.lib()
    out = np.empty((PARITY_WINDOWS, IN_DIM), dtype=np.float32)
    feat = np.empty(IN_DIM, dtype=np.float32)
    for w, (a, g) in enumerate(zip(*parity_windows())):
        c.fh_preprocess_imu_window(a, g, feat, 128, 1.0, 1.0)
        out[w] = feat
    return out


def replay_training(w0, X, y, epochs, batch_size, lr, seed):
    """The app's _trainLoop: one LCG for all epochs, consecutive batches."""
    c = common.lib()
    w = np.ascontiguousarray(w0, dtype=np.float32).copy()
    rng = Lcg(seed)
    order = list(range(len(y)))
    final_loss = float("nan")
    for _ in range(epochs):
        rng.shuffle(order)
        idx = np.asarray(order)
        total, batches = 0.0, 0
        for s in range(0, len(y), batch_size):
            b = idx[s : s + batch_size]
            total += c.fh_train_batch(w, np.ascontiguousarray(X[b]), np.ascontiguousarray(y[b]), len(b),
                                      IN_DIM, HID_DIM, OUT_DIM, lr)
            batches += 1
        final_loss = total / max(batches, 1)
    return w, final_loss


def per_class_accuracy(weights, X, y):
    pred = common.predict_proba(weights, X).argmax(axis=1)
    out = {}
    for k in range(OUT_DIM):
        mask = y == k
        out[str(k)] = float(np.mean(pred[mask] == k)) if mask.any() else None
    return float(np.mean(pred == y)), out


def _raw_functions():
    """fh_train_batch / fh_predict with plain void* arguments.

    The ndpointer argtypes in core_bridge validate every array on every call
    (about 10 us), which would swamp a 1 us fh_predict. Raw pointers keep the
    Python-side overhead close to a direct dart:ffi call, so PC and phone
    latencies are comparable.
    """
    c = common.lib()
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    train = ctypes.CFUNCTYPE(cf, vp, vp, vp, ci, ci, ci, ci, cf)(
        ctypes.cast(c.fh_train_batch, vp).value)
    predict = ctypes.CFUNCTYPE(None, vp, vp, vp, ci, ci, ci)(ctypes.cast(c.fh_predict, vp).value)
    return train, predict


def pc_latency(weights, X, y, lr):
    """Same protocol as the app: median of 15 single fh_train_batch calls on a
    fresh copy of the weights, and of fh_predict over the same windows."""
    train_fn, predict_fn = _raw_functions()
    probs = np.empty(OUT_DIM, dtype=np.float32)
    p_probs = probs.ctypes.data
    out = {}
    for s in [s for s in LATENCY_SIZES if s <= len(y)]:
        xb = np.ascontiguousarray(X[:s], dtype=np.float32)
        yb = np.ascontiguousarray(y[:s], dtype=np.int32)
        p_x, p_y = xb.ctypes.data, yb.ctypes.data
        rows = [p_x + i * IN_DIM * 4 for i in range(s)]
        train, pred = [], []
        for _ in range(LATENCY_REPEATS):
            w = np.ascontiguousarray(weights, dtype=np.float32).copy()
            p_w = w.ctypes.data
            t = time.perf_counter()
            train_fn(p_w, p_x, p_y, s, IN_DIM, HID_DIM, OUT_DIM, lr)
            train.append(1e3 * (time.perf_counter() - t))
            w[:] = weights
            t = time.perf_counter()
            for row in rows:
                predict_fn(p_w, row, p_probs, IN_DIM, HID_DIM, OUT_DIM)
            pred.append(1e3 * (time.perf_counter() - t))
        out[str(s)] = {"train_batch_ms": float(np.median(train)), "predict_ms": float(np.median(pred))}
    return out


def find_npz_by_sha(sha):
    for path in sorted(DATA_DIR.rglob("*.npz")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            return path
    return None


def weights_sha(w):
    return hashlib.sha256(np.asarray(w, dtype=np.float32).tobytes()).hexdigest()


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def verify_report(path):
    """Replay one device report on this PC and return the parity summary."""
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    res = {
        "report": Path(path).name,
        "device": {k: rep.get(k) for k in ("platform", "os_version", "dart_runtime", "app_version",
                                            "timestamp_utc", "input_mode", "dataset_name")},
        "checks": {},
        "max_abs_delta": {},
    }

    w0 = np.asarray(rep["initial_weights"], dtype=np.float32)
    w_dev = np.asarray(rep["final_weights"], dtype=np.float32)
    res["checks"]["initial_weights_sha256"] = weights_sha(w0) == rep["initial_weights_sha256"]
    res["checks"]["final_weights_sha256"] = weights_sha(w_dev) == rep["final_weights_sha256"]

    # (a) IMU preprocessing on identical synthetic windows.
    feats_pc = parity_features()
    feats_dev = np.asarray(rep["imu_preprocess_parity_features"], dtype=np.float32)
    res["max_abs_delta"]["imu_features"] = max_abs(feats_pc, feats_dev)

    # (b) fh_predict with the device's final weights on the device's features.
    probs_pc = common.predict_proba(w_dev, feats_dev)
    probs_dev = np.asarray(rep["parity_probabilities"], dtype=np.float32)
    res["max_abs_delta"]["probabilities"] = max_abs(probs_pc, probs_dev)

    # (c) Re-run the same training on x86-64.
    X = y = None
    if rep["input_mode"] == "dataset":
        npz = find_npz_by_sha(rep["dataset_sha256"])
        res["checks"]["dataset_sha256_found"] = npz is not None
        if npz is not None:
            res["dataset_path"] = str(npz.relative_to(common.REPO_ROOT))
            X, y = common.load_split(npz)
            res["checks"]["num_samples"] = len(y) == rep["num_samples"]
            w_pc, loss_pc = replay_training(w0, X, y, rep["epochs"], rep["batch_size"],
                                            rep["learning_rate"], rep["shuffle"]["seed"])
            res["max_abs_delta"]["weights"] = max_abs(w_pc, w_dev)
            res["weights_bitwise_equal"] = bool(np.array_equal(w_pc, w_dev))
            res["final_loss"] = {"pc": loss_pc, "device": rep["final_loss"]}
            acc_pc, per_class_pc = per_class_accuracy(w_pc, X, y)
            res["post_train_accuracy"] = {"pc": acc_pc, "device": rep["post_train_accuracy"]}
            res["per_class_accuracy_after"] = {"pc": per_class_pc, "device": rep["per_class_accuracy_after"]}
            res["weight_delta_l2_norm"] = {"pc": float(np.linalg.norm(w_pc.astype(np.float64) - w0)),
                                           "device": rep["weight_delta_l2_norm"]}
    else:
        res["checks"]["dataset_sha256_found"] = None
        res["note"] = "live sensor windows stay on the phone, so training is not replayed"

    if X is None:
        X, y = common.load_split(DATA_DIR / "centralized_train.npz")
    res["latency_ms"] = {"pc_x86_64": pc_latency(w0, X, y, rep["learning_rate"]),
                         "android_arm64_v8a": rep.get("batch_latency_ms") or {}}
    return res


def collect_reports(explicit):
    paths = [Path(p) for p in explicit]
    runs_dir = common.REPO_ROOT / "analytics" / "device_runs"
    if runs_dir.is_dir():
        paths += sorted(p for p in runs_dir.glob("*.json") if p not in paths)
    return paths


def print_result(r):
    d = r["max_abs_delta"]
    parts = [f"features {d['imu_features']:.3g}", f"probabilities {d['probabilities']:.3g}"]
    if "weights" in d:
        parts.append(f"weights {d['weights']:.3g}")
    print(f"parity {r['report']}: max |delta| " + ", ".join(parts))
    if r["checks"].get("dataset_sha256_found") is False:
        print("  dataset_sha256 matches no .npz in data/processed/; weights not replayed")
    lat = r["latency_ms"]
    for s, pc in lat["pc_x86_64"].items():
        dev = lat["android_arm64_v8a"].get(s)
        dev_txt = (f"android train {dev['train_batch_ms']:.3f} ms, predict {dev['predict_ms']:.3f} ms"
                   if dev else "android n/a")
        print(f"  batch {s}: pc train {pc['train_batch_ms']:.3f} ms, predict {pc['predict_ms']:.3f} ms; {dev_txt}")
