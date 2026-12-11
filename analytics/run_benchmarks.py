"""In-memory ML benchmarks for federative-har.

Runs every experiment in memory with fixed seeds, using data/processed/ and
the C99 core through ctypes. It never touches server/federative_har.db or
server/storage/, and writes only PNG charts and benchmark_summary.json to
analytics/output/benchmarks/.

Usage:
    python analytics/run_benchmarks.py [--rounds 15]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import CLASS_NAMES, DATA_DIR, HID_DIM, IN_DIM, OUT_DIM, plt  # noqa: E402

from server import core_bridge  # noqa: E402
from server.aggregator import compute_fedavg  # noqa: E402
from server.pretrain import cosine_lr, fold_standardization  # noqa: E402

SEED = 42
CLIENT_EPOCHS, CLIENT_BATCH, CLIENT_LR = 5, 32, 0.05  # dummy client defaults
OUT = common.OUTPUT_DIR / "benchmarks"
COLORS = {
    "centralized": "#1b1b1b",
    "fedavg_iid": "#1f77b4",
    "fedavg_non_iid": "#d62728",
    "pretrained_finetune": "#2ca02c",
}


def load_clients(kind, ids):
    return [common.load_split(DATA_DIR / kind / f"client_{i}.npz") for i in ids]


def train_local(weights, X, y, epochs, lr, batch, rng):
    """Plain SGD on raw features, as the dummy client and the phone do."""
    c = common.lib()
    w = weights.copy()
    loss = float("nan")
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        total, batches = 0.0, 0
        for s in range(0, len(y), batch):
            idx = perm[s : s + batch]
            xb = np.ascontiguousarray(X[idx])
            yb = np.ascontiguousarray(y[idx])
            total += c.fh_train_batch(w, xb, yb, len(yb), IN_DIM, HID_DIM, OUT_DIM, lr)
            batches += 1
        loss = total / max(batches, 1)
    return w, loss


def train_centralized(X, y, epochs, X_test=None, y_test=None, lr_max=0.05, lr_min=0.003, batch=32):
    """pretrain.py recipe (z-score, cosine LR, fold scaling into W1), in memory.

    Returns the folded weights and, if a test set is given, the
    (accuracy, loss) after each epoch, with epoch 0 being the random init.
    """
    c = common.lib()
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std < 1e-6] = 1.0
    Z = ((X - mean) / std).astype(np.float32)
    w = core_bridge.generate_initial_weights(seed=SEED)
    rng = np.random.default_rng(SEED)
    history = []
    if X_test is not None:
        history.append(common.evaluate(fold_standardization(w, mean, std), X_test, y_test)[:2])
    for epoch in range(epochs):
        lr = cosine_lr(epoch, epochs, lr_max, lr_min)
        perm = rng.permutation(len(y))
        Zs, ys = np.ascontiguousarray(Z[perm]), np.ascontiguousarray(y[perm])
        for s in range(0, len(y), batch):
            c.fh_train_batch(w, Zs[s : s + batch], ys[s : s + batch], len(ys[s : s + batch]),
                             IN_DIM, HID_DIM, OUT_DIM, lr)
        if X_test is not None:
            history.append(common.evaluate(fold_standardization(w, mean, std), X_test, y_test)[:2])
    return fold_standardization(w, mean, std), history


def run_fedavg(init_weights, clients, rounds, X_test, y_test, tag):
    """FedAvg weighted by sample count, as server/aggregator.py does."""
    w = init_weights.copy()
    acc, loss, _ = common.evaluate(w, X_test, y_test)
    hist = {"accuracy": [acc], "test_loss": [loss], "avg_local_loss": [None]}
    for r in range(1, rounds + 1):
        updates, losses = [], []
        for k, (X, y) in enumerate(clients):
            rng = np.random.default_rng([SEED, r, k, tag])
            wk, lk = train_local(w, X, y, CLIENT_EPOCHS, CLIENT_LR, CLIENT_BATCH, rng)
            updates.append((wk, len(y)))
            losses.append((lk, len(y)))
        w = compute_fedavg(updates)
        acc, loss, _ = common.evaluate(w, X_test, y_test)
        hist["accuracy"].append(acc)
        hist["test_loss"].append(loss)
        hist["avg_local_loss"].append(float(np.average([l for l, _ in losses], weights=[n for _, n in losses])))
    return w, hist


def chart_convergence(curves, central_final, rounds):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(rounds + 1)
    labels = {
        "centralized": "Centralized (epoch = round)",
        "fedavg_iid": "FedAvg, 10 IID clients",
        "fedavg_non_iid": "FedAvg, 10 non-IID clients",
        "pretrained_finetune": "Pretrained v0 (subj. 1-14) + FedAvg on subj. 15-20",
    }
    for key, h in curves.items():
        style = "--" if key == "centralized" else "-"
        ax1.plot(x, 100 * np.array(h["accuracy"]), style, marker="o", ms=3, lw=1.6,
                 color=COLORS[key], label=labels[key])
        ax2.plot(x, h["test_loss"], style, marker="o", ms=3, lw=1.6, color=COLORS[key], label=labels[key])
    ax1.axhline(100 * central_final, color="grey", lw=1, ls=":")
    ax1.annotate(f"Centralized, 60 epochs: {100 * central_final:.1f}%", (rounds, 100 * central_final),
                 xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color="grey")
    ax1.set(title="Test accuracy (subjects 21-24)", xlabel="Round", ylabel="Accuracy (%)", ylim=(0, 100))
    ax2.set(title="Test cross-entropy loss", xlabel="Round", ylabel="Loss", ylim=(0, None))
    for ax in (ax1, ax2):
        ax.set_xticks(x[:: max(1, rounds // 15)])
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(OUT / "01_convergence_comparison.png")
    plt.close(fig)


def chart_confusion_f1(cm, acc, title_model):
    precision, recall, f1 = common.per_class_prf(cm)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    im = common.plot_confusion(ax1, cm, f"Confusion matrix, {title_model} (acc. {100 * acc:.1f}%)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, format=lambda v, _: f"{100 * v:.0f}%")
    y = np.arange(OUT_DIM)
    h = 0.26
    for off, vals, name, col in [(-h, precision, "Precision", "#1f77b4"),
                                 (0, recall, "Recall", "#ff7f0e"),
                                 (h, f1, "F1-score", "#2ca02c")]:
        bars = ax2.barh(y + off, vals, height=h, label=name, color=col)
        ax2.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=7, padding=2)
    ax2.set_yticks(y, CLASS_NAMES)
    ax2.invert_yaxis()
    ax2.set(xlim=(0, 1.12), xlabel="Score", title="Per-class precision, recall, F1")
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, -0.22), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "02_confusion_matrix_and_f1.png")
    plt.close(fig)
    return precision, recall, f1


def forgetting_experiment(base_w, X_test, y_test, X_local, y_local):
    """Single-class overwrite (each class in turn) vs balanced replay fine-tuning."""
    rng = np.random.default_rng(SEED)
    out = {"overwrite": {}}

    def score(w):
        acc, loss, pred = common.evaluate(w, X_test, y_test)
        _, recall, _ = common.per_class_prf(common.confusion_matrix(y_test, pred))
        return {"accuracy": acc, "test_loss": loss, "per_class_recall": recall.tolist()}

    out["before"] = score(base_w)
    for c in range(OUT_DIM):
        Xs, ys = X_local[y_local == c], y_local[y_local == c]
        w, _ = train_local(base_w, Xs, ys, epochs=10, lr=0.05, batch=32, rng=np.random.default_rng(SEED))
        out["overwrite"][CLASS_NAMES[c]] = {**score(w), "windows": int(len(ys))}
    # Balanced replay buffer: 30 windows per class, like the app's LiveReplayBuffer.
    idx = np.concatenate([rng.choice(np.flatnonzero(y_local == c), 30, replace=False) for c in range(OUT_DIM)])
    w_rep, _ = train_local(base_w, X_local[idx], y_local[idx], epochs=2, lr=0.005, batch=32,
                           rng=np.random.default_rng(SEED + 1))
    out["balanced_replay"] = {**score(w_rep), "windows": int(len(idx))}
    out["worst_overwrite_class"] = min(out["overwrite"], key=lambda k: out["overwrite"][k]["accuracy"])
    return out


def chart_forgetting(res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    names = ["Converged"] + [f"Only\n{c}" for c in CLASS_NAMES] + ["Balanced\nreplay"]
    accs = ([res["before"]["accuracy"]] + [res["overwrite"][c]["accuracy"] for c in CLASS_NAMES]
            + [res["balanced_replay"]["accuracy"]])
    cols = ["#7f7f7f"] + ["#d62728"] * OUT_DIM + ["#2ca02c"]
    bars = ax1.bar(range(len(accs)), [100 * a for a in accs], color=cols, width=0.65)
    ax1.bar_label(bars, labels=[f"{100 * a:.1f}" for a in accs], padding=2, fontsize=8)
    ax1.axhline(100 * res["before"]["accuracy"], color="#7f7f7f", lw=1, ls=":")
    ax1.set_xticks(range(len(accs)), names, fontsize=8)
    ax1.set(ylim=(0, 105), ylabel="Test accuracy (%)",
            title="Global accuracy after one local update")
    ax1.text(0.5, -0.2, "Red: single-class overwrite (lr 0.05, 10 epochs).  "
             "Green: 6 x 30 balanced windows (lr 0.005, 2 epochs).",
             transform=ax1.transAxes, ha="center", fontsize=8, color="#444444")

    worst = res["worst_overwrite_class"]
    series = [("Converged", res["before"], "#7f7f7f"),
              (f"Only {worst} (worst case)", res["overwrite"][worst], "#d62728"),
              ("Balanced replay", res["balanced_replay"], "#2ca02c")]
    x = np.arange(OUT_DIM)
    w = 0.27
    for i, (n, r, c) in enumerate(series):
        ax2.bar(x + (i - 1) * w, 100 * np.array(r["per_class_recall"]), width=w, color=c, label=n)
    ax2.set_xticks(x, CLASS_NAMES, fontsize=8)
    ax2.set(ylim=(0, 105), ylabel="Recall (%)", title="Per-class recall on subjects 21-24")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "03_catastrophic_forgetting_vs_replay.png")
    plt.close(fig)


def efficiency_benchmark(X_train, y_train, mean_client_samples):
    c = common.lib()
    bundle = json.loads((DATA_DIR / "mobile_demo_bundle.json").read_text(encoding="utf-8"))
    acc_w = np.asarray(bundle["windows_xyz"], dtype=np.float32)
    gyr_w = np.asarray(bundle["windows_gyro_xyz"], dtype=np.float32)
    win = acc_w.shape[1]
    feat = np.empty(IN_DIM, dtype=np.float32)
    w0 = core_bridge.generate_initial_weights(seed=SEED)
    rng = np.random.default_rng(SEED)
    batch_sizes = [32, 64, 128, 256]
    reps = 30
    timing = {}
    for bs in batch_sizes:
        pre, train = [], []
        sel = rng.choice(len(acc_w), bs, replace=True)
        accs = [np.ascontiguousarray(acc_w[i].ravel()) for i in sel]
        gyrs = [np.ascontiguousarray(gyr_w[i].ravel()) for i in sel]
        idx = rng.choice(len(y_train), bs, replace=False)
        xb, yb = np.ascontiguousarray(X_train[idx]), np.ascontiguousarray(y_train[idx])
        for _ in range(reps):
            t = time.perf_counter()
            for a, g in zip(accs, gyrs):
                c.fh_preprocess_imu_window(a, g, feat, win, 1.0, 1.0)
            pre.append(1e3 * (time.perf_counter() - t))
            w = w0.copy()
            t = time.perf_counter()
            c.fh_train_batch(w, xb, yb, bs, IN_DIM, HID_DIM, OUT_DIM, 0.01)
            train.append(1e3 * (time.perf_counter() - t))
        timing[bs] = {"feature_extraction_ms": float(np.median(pre)), "train_batch_ms": float(np.median(train))}

    n = int(round(mean_client_samples))
    payload = {
        "model_weights_bytes": int(core_bridge.weights_count() * 4),
        "features_bytes": int(n * IN_DIM * 4),
        "raw_imu_windows_bytes": int(n * win * 6 * 4),
        "client_windows": n,
    }
    return timing, payload


def human_bytes(b):
    """Decimal units (1 kB = 1000 B), so 9752 B reads as 9.75 kB."""
    if b < 1e3:
        return f"{b:.0f} B"
    if b < 1e6:
        return f"{b / 1e3:.2f} kB" if b < 1e4 else f"{b / 1e3:.1f} kB"
    return f"{b / 1e6:.2f} MB"


def chart_efficiency(timing, payload):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    bs = list(timing)
    x = np.arange(len(bs))
    pre = [timing[b]["feature_extraction_ms"] for b in bs]
    tr = [timing[b]["train_batch_ms"] for b in bs]
    ax1.bar(x, pre, 0.55, label="fh_preprocess_imu_window (x batch)", color="#1f77b4")
    bars = ax1.bar(x, tr, 0.55, bottom=pre, label="fh_train_batch", color="#ff7f0e")
    ax1.bar_label(bars, labels=[f"{p + t:.2f} ms" for p, t in zip(pre, tr)], padding=3, fontsize=8)
    ax1.set_xticks(x, [str(b) for b in bs])
    ax1.set(xlabel="Batch size (windows)", ylabel="Time (ms, median of 30)",
            title="C99 core time per batch (this PC)", ylim=(0, 1.2 * max(p + t for p, t in zip(pre, tr))))
    ax1.legend(loc="upper left")

    items = [("Model update\n(2438 x float32)", payload["model_weights_bytes"], "#2ca02c"),
             (f"31 features x {payload['client_windows']}\nwindows", payload["features_bytes"], "#ff7f0e"),
             (f"Raw 6-axis IMU\n{payload['client_windows']} x 128 x 6", payload["raw_imu_windows_bytes"], "#d62728")]
    bars = ax2.bar(range(3), [b for _, b, _ in items], color=[c for _, _, c in items], width=0.55)
    ax2.bar_label(bars, labels=[human_bytes(b) for _, b, _ in items], padding=3, fontsize=8)
    ax2.set_yscale("log")
    ax2.set_xticks(range(3), [n for n, _, _ in items], fontsize=8)
    ax2.set(ylabel="Bytes per client per round (log)", title="Upload payload: weights vs data",
            ylim=(1e3, 3 * payload["raw_imu_windows_bytes"]))
    fig.tight_layout()
    fig.savefig(OUT / "04_efficiency_benchmarks.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="In-memory federative-har benchmarks")
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    rounds = args.rounds

    common.setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    X_tr, y_tr = common.load_split(DATA_DIR / "centralized_train.npz")
    X_te, y_te = common.load_split(DATA_DIR / "global_test.npz")
    iid = load_clients("iid", range(10))
    non_iid = load_clients("non_iid", range(10))
    random_w = core_bridge.generate_initial_weights(seed=SEED)

    print("centralized baseline")
    _, central_hist = train_centralized(X_tr, y_tr, rounds, X_te, y_te)
    central_w, _ = train_centralized(X_tr, y_tr, 60)
    central_acc, central_loss, central_pred = common.evaluate(central_w, X_te, y_te)

    print("fedavg iid")
    _, iid_hist = run_fedavg(random_w, iid, rounds, X_te, y_te, tag=1)
    print("fedavg non-iid")
    non_iid_w, non_iid_hist = run_fedavg(random_w, non_iid, rounds, X_te, y_te, tag=2)

    print("pretrained v0 + fedavg on unseen subjects")
    X_pre = np.concatenate([X for X, _ in non_iid[:7]])
    y_pre = np.concatenate([y for _, y in non_iid[:7]])
    v0_w, _ = train_centralized(X_pre, y_pre, 60)
    _, ft_hist = run_fedavg(v0_w, non_iid[7:], rounds, X_te, y_te, tag=3)

    curves = {
        "centralized": {"accuracy": [a for a, _ in central_hist], "test_loss": [l for _, l in central_hist]},
        "fedavg_iid": iid_hist,
        "fedavg_non_iid": non_iid_hist,
        "pretrained_finetune": ft_hist,
    }
    chart_convergence(curves, central_acc, rounds)

    print("confusion matrix and forgetting")
    cm = common.confusion_matrix(y_te, central_pred)
    precision, recall, f1 = chart_confusion_f1(cm, central_acc, "centralized 60 epochs")
    _, _, fed_pred = common.evaluate(non_iid_w, X_te, y_te)
    fed_cm = common.confusion_matrix(y_te, fed_pred)
    _, _, fed_f1 = common.per_class_prf(fed_cm)

    X_loc, y_loc = non_iid[9]
    forgetting = forgetting_experiment(central_w, X_te, y_te, X_loc, y_loc)
    chart_forgetting(forgetting)

    print("efficiency")
    timing, payload = efficiency_benchmark(X_tr, y_tr, np.mean([len(y) for _, y in non_iid]))
    chart_efficiency(timing, payload)

    summary = {
        "seed": SEED,
        "rounds": rounds,
        "client_training": {"epochs": CLIENT_EPOCHS, "batch_size": CLIENT_BATCH, "lr": CLIENT_LR},
        "test_set": {"subjects": "21-24", "windows": int(len(y_te))},
        "convergence": curves,
        "centralized_60_epochs": {"accuracy": central_acc, "test_loss": central_loss},
        "final_accuracy": {k: v["accuracy"][-1] for k, v in curves.items()},
        "converged_model_metrics": {
            "model": "centralized, 60 epochs",
            "accuracy": central_acc,
            "confusion_matrix": cm.tolist(),
            "precision": dict(zip(CLASS_NAMES, precision.tolist())),
            "recall": dict(zip(CLASS_NAMES, recall.tolist())),
            "f1": dict(zip(CLASS_NAMES, f1.tolist())),
            "macro_f1": float(f1.mean()),
        },
        "fedavg_non_iid_final_metrics": {
            "accuracy": non_iid_hist["accuracy"][-1],
            "confusion_matrix": fed_cm.tolist(),
            "f1": dict(zip(CLASS_NAMES, fed_f1.tolist())),
            "macro_f1": float(fed_f1.mean()),
        },
        "forgetting_vs_replay": forgetting,
        "efficiency": {"timing_ms_by_batch_size": timing, "payload": payload},
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    (OUT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fa = summary["final_accuracy"]
    print(
        f"round {rounds} accuracy: centralized {fa['centralized']:.3f}, iid {fa['fedavg_iid']:.3f}, "
        f"non-iid {fa['fedavg_non_iid']:.3f}, pretrained+finetune {fa['pretrained_finetune']:.3f}"
    )
    worst = forgetting["worst_overwrite_class"]
    print(
        f"forgetting: before {forgetting['before']['accuracy']:.3f}, "
        f"worst overwrite ({worst}) {forgetting['overwrite'][worst]['accuracy']:.3f}, "
        f"replay {forgetting['balanced_replay']['accuracy']:.3f}"
    )
    print(f"wrote {OUT} in {summary['runtime_s']} s")


if __name__ == "__main__":
    main()
