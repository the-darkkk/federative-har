"""Pretrain the baseline v0 model on data/processed/centralized_train.npz.

Trains the 16 -> 64 -> 6 MLP with the C99 core (fh_train_batch) and writes
float32 weights to server/storage/pretrained_v0.bin.

Features are z-scored during training for well-conditioned SGD, then the
normalization is folded into the first layer (W1' = W1 / std,
b1' = b1 - W1' @ mean). The saved weights therefore take the raw 16 features
that every client produces, with no extra preprocessing step.

Usage:
    python server/pretrain.py [--epochs 60] [--output server/storage/pretrained_v0.bin]
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from server import config, core_bridge

TARGET_VAL_ACCURACY = 0.80


@dataclass
class PretrainResult:
    weights: np.ndarray
    epochs: int
    final_train_loss: float
    val_accuracy: Optional[float]


def cosine_lr(epoch: int, epochs: int, lr_max: float, lr_min: float) -> float:
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * epoch / epochs))


def fold_standardization(weights: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Rewrite W1/b1 so the model accepts raw features instead of z-scores."""
    in_dim, hid_dim = config.IN_DIM, config.HID_DIM
    n_w1 = in_dim * hid_dim
    w = weights.astype(np.float64)
    W1 = w[:n_w1].reshape(hid_dim, in_dim)
    b1 = w[n_w1 : n_w1 + hid_dim]
    W1f = W1 / std
    b1f = b1 - W1f @ mean
    out = w.copy()
    out[:n_w1] = W1f.ravel()
    out[n_w1 : n_w1 + hid_dim] = b1f
    return out.astype(np.float32)


def pretrain(
    train_path: Path | str = config.CENTRALIZED_TRAIN_PATH,
    test_path: Optional[Path | str] = config.GLOBAL_TEST_PATH,
    epochs: int = config.PRETRAIN_EPOCHS,
    batch_size: int = 32,
    lr_max: float = 0.05,
    lr_min: float = 0.005,
    seed: int = config.INIT_SEED,
) -> PretrainResult:
    lib = core_bridge.get_core_lib()
    in_dim, hid_dim, out_dim = config.IN_DIM, config.HID_DIM, config.OUT_DIM

    X, y = core_bridge.load_feature_split(train_path, in_dim)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std < 1e-6] = 1.0
    Z = ((X - mean) / std).astype(np.float32)

    weights = core_bridge.generate_initial_weights(seed=seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    final_loss = float("nan")

    for epoch in range(epochs):
        lr = cosine_lr(epoch, epochs, lr_max, lr_min)
        perm = rng.permutation(n)
        Zs = np.ascontiguousarray(Z[perm])
        ys = np.ascontiguousarray(y[perm])
        loss_sum = 0.0
        for start in range(0, n, batch_size):
            xb = Zs[start : start + batch_size]
            yb = ys[start : start + batch_size]
            loss = lib.fh_train_batch(weights, xb, yb, len(yb), in_dim, hid_dim, out_dim, lr)
            loss_sum += float(loss) * len(yb)
        final_loss = loss_sum / n
        if not math.isfinite(final_loss):
            raise RuntimeError(f"pretraining diverged at epoch {epoch + 1}")

    folded = fold_standardization(weights, mean, std)
    val_acc = None
    if test_path is not None and Path(test_path).is_file():
        val_acc = core_bridge.evaluate_weights(folded, test_path, in_dim, hid_dim, out_dim)
    return PretrainResult(folded, epochs, final_loss, val_acc)


def save_weights(weights: np.ndarray, path: Path | str = config.PRETRAINED_WEIGHTS_PATH) -> Path:
    path = Path(path)
    if weights.dtype != np.float32 or weights.size != config.WEIGHTS_COUNT:
        raise ValueError(f"expected {config.WEIGHTS_COUNT} float32 weights, got {weights.size} {weights.dtype}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(weights.tobytes())
    return path


def load_pretrained(path: Path | str = config.PRETRAINED_WEIGHTS_PATH) -> Optional[np.ndarray]:
    """Return pretrained weights if the file exists and has WEIGHTS_COUNT floats."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != config.WEIGHTS_COUNT * 4:
        return None
    weights = np.frombuffer(path.read_bytes(), dtype=np.float32).copy()
    return weights if np.isfinite(weights).all() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain baseline v0 for federative_har")
    parser.add_argument("--train", type=Path, default=config.CENTRALIZED_TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=config.GLOBAL_TEST_PATH)
    parser.add_argument("--epochs", type=int, default=config.PRETRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-max", type=float, default=0.05)
    parser.add_argument("--lr-min", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=config.INIT_SEED)
    parser.add_argument("--output", type=Path, default=config.PRETRAINED_WEIGHTS_PATH)
    args = parser.parse_args()

    result = pretrain(args.train, args.test, args.epochs, args.batch_size, args.lr_max, args.lr_min, args.seed)
    out = save_weights(result.weights, args.output)
    acc = "n/a" if result.val_accuracy is None else f"{result.val_accuracy:.4f}"
    print(
        f"epochs={result.epochs} final_train_loss={result.final_train_loss:.4f} "
        f"val_accuracy={acc} weights={out} ({result.weights.size} floats)"
    )
    if result.val_accuracy is not None and result.val_accuracy < TARGET_VAL_ACCURACY:
        print(
            f"note: val_accuracy below {TARGET_VAL_ACCURACY:.2f}; magnitude-only features cannot "
            "reliably separate Sitting from Standing on unseen subjects"
        )


if __name__ == "__main__":
    main()
