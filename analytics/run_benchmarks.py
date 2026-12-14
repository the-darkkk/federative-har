"""In-memory ML benchmarks for federative-har (chart labels in Ukrainian).

Runs every experiment in memory with fixed seeds, using data/processed/ and
the C99 core through ctypes. It never touches server/federative_har.db or
server/storage/, and writes only PNG charts and benchmark_summary.json to
analytics/output/benchmarks/.

Optionally verifies training reports exported by the Android app (Settings ->
Save Last Training JSON): pass --device-json, or drop the files into
analytics/device_runs/, which is scanned automatically.

Usage:
    python analytics/run_benchmarks.py [--rounds 15] [--device-json report.json ...]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import device_parity  # noqa: E402
from common import CLASS_NAMES, CLASS_NAMES_UA, DATA_DIR, HID_DIM, IN_DIM, OUT_DIM, plt  # noqa: E402

from server import core_bridge  # noqa: E402
from server.aggregator import compute_fedavg  # noqa: E402
from server.pretrain import cosine_lr, fold_standardization  # noqa: E402

SEED = 42
CENTRAL_EPOCHS = 60
CLIENT_EPOCHS, CLIENT_BATCH, CLIENT_LR = 5, 32, 0.05  # dummy client defaults
OUT = common.OUTPUT_DIR / "benchmarks"
TEST_SET = {"source": "data/processed/global_test.npz", "subjects": [21, 22, 23, 24]}

REGIMES = {
    "centralized": ("Централізоване навчання (60 епох)", "#1b1b1b"),
    "fedavg_iid": ("FedAvg з нуля (IID)", "#1f77b4"),
    "fedavg_non_iid": ("FedAvg з нуля (Non-IID)", "#d62728"),
    "pretrained_finetune": ("Базова модель v0 + FedAvg (Non-IID)", "#2ca02c"),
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


# Experiment 1: convergence and final-model quality

def chart_convergence(curves, rounds):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for key, h in curves.items():
        label, color = REGIMES[key]
        if key == "centralized":
            # 60 epochs drawn over the same axis: one round = 60 / rounds epochs.
            x = np.arange(len(h["accuracy"])) * rounds / CENTRAL_EPOCHS
            kw = dict(ls="--", lw=1.6)
        else:
            x = np.arange(len(h["accuracy"]))
            kw = dict(ls="-", lw=1.6, marker="o", ms=3)
        ax1.plot(x, 100 * np.array(h["accuracy"]), color=color, label=label, **kw)
        ax2.plot(x, h["test_loss"], color=color, label=label, **kw)
    ax1.set(title="Точність на тестовій вибірці (суб'єкти 21–24)", xlabel="Раунд FedAvg",
            ylabel="Точність (%)", ylim=(0, 100))
    ax2.set(title="Крос-ентропія на тестовій вибірці", xlabel="Раунд FedAvg", ylabel="Втрати", ylim=(0, None))
    ticks = np.arange(rounds + 1)[:: max(1, rounds // 15)]
    for ax in (ax1, ax2):
        ax.set_xticks(ticks)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.text(0.5, -0.14, f"Централізоване навчання: {CENTRAL_EPOCHS} епох, "
             f"{CENTRAL_EPOCHS // rounds} епохи на поділку осі. FedAvg: 10 клієнтів, "
             f"{CLIENT_EPOCHS} локальних епох, lr={CLIENT_LR}.", ha="center", fontsize=8, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "01_convergence_comparison.png")
    plt.close(fig)


def chart_confusion_grid(final_metrics):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
    im = None
    for i, (ax, (key, m)) in enumerate(zip(axes.ravel(), final_metrics.items())):
        cm = np.array(m["confusion_matrix"])
        title = f"{REGIMES[key][0]}\nточність {100 * m['accuracy']:.1f}%, macro-F1 {m['macro_f1']:.3f}"
        im = common.plot_confusion(ax, cm, title, fontsize=7)
        ax.title.set_fontsize(10)
        # Shared axes: class names only along the outer edges.
        if i < 2:
            ax.set_xticklabels([])
            ax.set_xlabel("")
        if i % 2 == 1:
            ax.set_yticklabels([])
            ax.set_ylabel("")
    fig.subplots_adjust(hspace=0.18, wspace=0.08)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, format=lambda v, _: f"{100 * v:.0f}%")
    fig.suptitle("Нормовані матриці помилок фінальних моделей (суб'єкти 21–24)", fontweight="bold")
    fig.savefig(OUT / "02_confusion_matrix_and_f1.png")
    plt.close(fig)


# Experiment 2: catastrophic forgetting ablation

ABLATION = [
    # key, label, classes and windows per class (None = all windows), lr, epochs
    ("walking_lr0.05_10ep", "1 клас (Ходьба)\nlr=0.05, 10 епох", [2], None, 0.05, 10),
    ("walking_lr0.005_2ep", "1 клас (Ходьба)\nlr=0.005, 2 епохи", [2], None, 0.005, 2),
    ("balanced_lr0.05_10ep", "Збалансований буфер\n6×30 = 180 вікон, lr=0.05, 10 епох",
     list(range(OUT_DIM)), 30, 0.05, 10),
    ("balanced_lr0.005_2ep", "Збалансований буфер\n6×30 = 180 вікон, lr=0.005, 2 епохи",
     list(range(OUT_DIM)), 30, 0.005, 2),
    ("app_sitting_walking_lr0.005_2ep", "Сценарій додатка: Сидіння + Ходьба\n2×20 = 40 вікон, lr=0.005, 2 епохи",
     [4, 2], 20, 0.005, 2),
]


def forgetting_ablation(base_w, X_test, y_test, X_local, y_local):
    rng = np.random.default_rng(SEED)

    def score(w):
        acc, loss, pred = common.evaluate(w, X_test, y_test)
        metrics = common.classification_metrics(y_test, pred)
        return {"accuracy": acc, "test_loss": loss, "macro_f1": metrics["macro_f1"],
                "per_class_recall": [metrics["recall"][c] for c in CLASS_NAMES]}

    results = {"before": {"label": "До оновлення", **score(base_w)}}
    for key, label, classes, per_class, lr, epochs in ABLATION:
        idx = []
        for c in classes:
            pool = np.flatnonzero(y_local == c)
            idx.append(pool if per_class is None else rng.choice(pool, per_class, replace=False))
        idx = np.concatenate(idx)
        w, _ = train_local(base_w, X_local[idx], y_local[idx], epochs, lr, 32, np.random.default_rng(SEED))
        results[key] = {"label": label.replace("\n", " "), "classes": [CLASS_NAMES[c] for c in classes],
                        "windows": int(len(idx)), "lr": lr, "epochs": epochs, **score(w)}
    return results


def chart_forgetting(res):
    keys = ["before"] + [a[0] for a in ABLATION]
    labels = ["До оновлення"] + [a[1] for a in ABLATION]
    accs = [100 * res[k]["accuracy"] for k in keys]
    colors = ["#7f7f7f", "#d62728", "#ff9896", "#9467bd", "#2ca02c", "#17becf"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(keys))
    bars = ax1.barh(y, accs, color=colors, height=0.6)
    ax1.bar_label(bars, labels=[f"{a:.1f}%" for a in accs], padding=3, fontsize=8)
    ax1.axvline(accs[0], color="#7f7f7f", lw=1, ls=":")
    ax1.set_yticks(y, labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set(xlim=(0, 108), xlabel="Точність (%)", title="Глобальна точність після локального оновлення")

    recall = np.array([res[k]["per_class_recall"] for k in keys])
    im = ax2.imshow(100 * recall, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax2.grid(False)
    ax2.set_xticks(range(OUT_DIM), CLASS_NAMES_UA, rotation=30, ha="right", fontsize=8)
    ax2.set_yticks(y, [])
    for i in range(len(keys)):
        for j in range(OUT_DIM):
            v = 100 * recall[i, j]
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                     color="white" if v < 25 or v > 85 else "black")
    ax2.set_title("Повнота (recall) за класами, %")
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    fig.text(0.5, -0.02, "Базова модель: централізоване навчання, 60 епох. Локальні дані: суб'єкти 19–20 "
             "(non_iid/client_9). Оцінка: global_test.npz, суб'єкти 21–24.",
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "03_catastrophic_forgetting_vs_replay.png")
    plt.close(fig)


# Experiment 3: efficiency and cross-platform parity

def efficiency_benchmark(X_train, y_train, mean_client_samples):
    c = common.lib()
    bundle = json.loads((DATA_DIR / "mobile_demo_bundle.json").read_text(encoding="utf-8"))
    acc_w = np.asarray(bundle["windows_xyz"], dtype=np.float32)
    gyr_w = np.asarray(bundle["windows_gyro_xyz"], dtype=np.float32)
    win = acc_w.shape[1]
    feat = np.empty(IN_DIM, dtype=np.float32)
    rng = np.random.default_rng(SEED)
    w0 = core_bridge.generate_initial_weights(seed=SEED)
    latency = device_parity.pc_latency(w0, X_train, y_train, CLIENT_LR)
    for s in device_parity.LATENCY_SIZES:
        sel = rng.choice(len(acc_w), s, replace=True)
        accs = [np.ascontiguousarray(acc_w[i].ravel()) for i in sel]
        gyrs = [np.ascontiguousarray(gyr_w[i].ravel()) for i in sel]
        times = []
        for _ in range(device_parity.LATENCY_REPEATS):
            t = time.perf_counter()
            for a, g in zip(accs, gyrs):
                c.fh_preprocess_imu_window(a, g, feat, win, 1.0, 1.0)
            times.append(1e3 * (time.perf_counter() - t))
        latency[str(s)]["preprocess_ms"] = float(np.median(times))

    n = int(round(mean_client_samples))
    payload = {
        "model_weights_bytes": int(core_bridge.weights_count() * 4),
        "features_bytes": int(n * IN_DIM * 4),
        "raw_imu_windows_bytes": int(n * win * 6 * 4),
        "client_windows": n,
    }
    return latency, payload


def human_bytes(b):
    """Decimal units (1 кБ = 1000 Б), so 9752 Б reads as 9.75 кБ."""
    if b < 1e3:
        return f"{b:.0f} Б"
    if b < 1e6:
        return f"{b / 1e3:.2f} кБ" if b < 1e4 else f"{b / 1e3:.1f} кБ"
    return f"{b / 1e6:.2f} МБ"


def chart_efficiency(latency, payload, device):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))
    sizes = list(latency)
    series = [("ПК x86-64: fh_preprocess_imu_window × B", [latency[s]["preprocess_ms"] for s in sizes], "#aec7e8", None),
              ("ПК x86-64: fh_train_batch", [latency[s]["train_batch_ms"] for s in sizes], "#1f77b4", None),
              ("ПК x86-64: fh_predict × B", [latency[s]["predict_ms"] for s in sizes], "#ff7f0e", None)]
    if device:
        lat = device["latency_ms"]["android_arm64_v8a"]
        series += [("Android arm64-v8a: fh_train_batch", [lat.get(s, {}).get("train_batch_ms", np.nan) for s in sizes],
                    "#1f77b4", "//"),
                   ("Android arm64-v8a: fh_predict × B", [lat.get(s, {}).get("predict_ms", np.nan) for s in sizes],
                    "#ff7f0e", "//")]
    x = np.arange(len(sizes))
    w = 0.8 / len(series)
    for i, (name, vals, color, hatch) in enumerate(series):
        ax1.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=name, color=color, hatch=hatch,
                edgecolor="white" if hatch else None)
    ax1.set_xticks(x, sizes)
    ax1.set(xlabel="Розмір батча B (вікон)", ylabel="Час (мс, медіана з 15)", title="Час виконання C99-ядра")
    ax1.legend(loc="upper left", fontsize=7)

    n = payload["client_windows"]
    items = [("Оновлення моделі\n(2438 × float32)", payload["model_weights_bytes"], "#2ca02c"),
             (f"31 ознака × {n}\nвікон", payload["features_bytes"], "#ff7f0e"),
             (f"Сирі 6-осьові IMU\n{n} × 128 × 6", payload["raw_imu_windows_bytes"], "#d62728")]
    bars = ax2.bar(range(3), [b for _, b, _ in items], color=[c for _, _, c in items], width=0.55)
    ax2.bar_label(bars, labels=[human_bytes(b) for _, b, _ in items], padding=3, fontsize=8)
    ax2.set_yscale("log")
    ax2.set_xticks(range(3), [name for name, _, _ in items], fontsize=8)
    ax2.set(ylabel="Байт на клієнта за раунд (лог. шкала)", title="Обсяг передачі: ваги проти даних",
            ylim=(1e3, 3 * payload["raw_imu_windows_bytes"]))
    fig.tight_layout()
    fig.savefig(OUT / "04_efficiency_benchmarks.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="In-memory federative-har benchmarks")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--device-json", nargs="*", default=[],
                        help="training reports exported by the Android app; analytics/device_runs/*.json "
                             "is scanned as well")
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

    print("experiment 1: convergence")
    central_w, central_hist = train_centralized(X_tr, y_tr, CENTRAL_EPOCHS, X_te, y_te)
    iid_w, iid_hist = run_fedavg(random_w, iid, rounds, X_te, y_te, tag=1)
    non_iid_w, non_iid_hist = run_fedavg(random_w, non_iid, rounds, X_te, y_te, tag=2)
    X_pre = np.concatenate([X for X, _ in non_iid[:7]])
    y_pre = np.concatenate([y for _, y in non_iid[:7]])
    v0_w, _ = train_centralized(X_pre, y_pre, CENTRAL_EPOCHS)
    ft_w, ft_hist = run_fedavg(v0_w, non_iid[7:], rounds, X_te, y_te, tag=3)

    curves = {
        "centralized": {"accuracy": [a for a, _ in central_hist], "test_loss": [l for _, l in central_hist],
                        "x_unit": "epoch"},
        "fedavg_iid": iid_hist,
        "fedavg_non_iid": non_iid_hist,
        "pretrained_finetune": ft_hist,
    }
    chart_convergence(curves, rounds)

    final_metrics = {}
    for key, w in [("centralized", central_w), ("fedavg_iid", iid_w),
                   ("fedavg_non_iid", non_iid_w), ("pretrained_finetune", ft_w)]:
        final_metrics[key] = common.classification_metrics(y_te, common.evaluate(w, X_te, y_te)[2])
    chart_confusion_grid(final_metrics)

    print("experiment 2: forgetting ablation")
    X_loc, y_loc = non_iid[9]
    ablation = forgetting_ablation(central_w, X_te, y_te, X_loc, y_loc)
    chart_forgetting(ablation)

    print("experiment 3: efficiency and device parity")
    parity = []
    for path in device_parity.collect_reports(args.device_json):
        r = device_parity.verify_report(path)
        device_parity.print_result(r)
        parity.append(r)
    latest_device = max(parity, key=lambda r: r["device"].get("timestamp_utc") or "") if parity else None
    latency, payload = efficiency_benchmark(X_tr, y_tr, np.mean([len(y) for _, y in non_iid]))
    chart_efficiency(latency, payload, latest_device)

    summary = {
        "seed": SEED,
        "rounds": rounds,
        "test_set": {**TEST_SET, "windows": int(len(y_te))},
        "experiment_1": {
            "client_training": {"epochs": CLIENT_EPOCHS, "batch_size": CLIENT_BATCH, "lr": CLIENT_LR},
            "centralized_epochs": CENTRAL_EPOCHS,
            "pretrained_v0": {"train_subjects": "1-14 (non_iid/client_0..6)",
                              "finetune_subjects": "15-20 (non_iid/client_7..9)"},
            "convergence": curves,
            "final_metrics": final_metrics,
        },
        "experiment_2": {
            "evaluation": {**TEST_SET, "windows": int(len(y_te))},
            "base_model": "centralized, 60 epochs",
            "local_data": {"source": "data/processed/non_iid/client_9.npz", "subjects": [19, 20]},
            "results": ablation,
        },
        "experiment_3": {
            "pc_latency_ms": latency,
            "payload": payload,
            "device_parity": parity,
        },
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    (OUT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fm = final_metrics
    print("final accuracy: " + ", ".join(f"{k} {fm[k]['accuracy']:.3f}" for k in fm))
    print("forgetting: " + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in ablation.items()))
    print(f"wrote {OUT} in {summary['runtime_s']} s")


if __name__ == "__main__":
    main()
