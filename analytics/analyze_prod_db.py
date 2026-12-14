"""Read-only analytics for the production server state.

Opens server/federative_har.db in SQLite read-only URI mode and reads
server/storage/model_v*.bin without modifying anything. Writes PNG charts and
prod_summary.json to analytics/output/production/.

Usage:
    python analytics/analyze_prod_db.py [--db server/federative_har.db]
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import DATA_DIR, REPO_ROOT, plt  # noqa: E402

from server import config  # noqa: E402

OUT = common.OUTPUT_DIR / "production"
STORAGE = REPO_ROOT / "server" / "storage"
PLATFORM_COLORS = {"android": "#2ca02c", "dummy_pc": "#1f77b4"}
STATUS_COLORS = {"accepted": "#2ca02c", "rejected_stale": "#ff7f0e", "duplicate": "#9467bd"}
STATUS_UA = {"accepted": "прийнято", "rejected_stale": "відхилено\n(застаріла версія)",
             "duplicate": "дублікат", "rejected": "відхилено"}
MODE_UA = {"dataset": "набір даних (.npz)", "sensor": "живі сенсори"}


def connect_ro(db_path):
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def fetch(conn, sql):
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def model_path(row):
    """Stored path if it exists, else server/storage/model_vN.bin."""
    p = Path(row["file_path"])
    return p if p.is_file() else STORAGE / f"model_v{row['version']}.bin"


def chart_progression(models):
    v = [m["version"] for m in models]
    acc = [100 * m["val_accuracy"] if m["val_accuracy"] is not None else np.nan for m in models]
    loss = [m["avg_local_loss"] if m["participants_count"] > 0 else np.nan for m in models]
    fig, ax1 = plt.subplots(figsize=(max(8, 0.55 * len(v) + 3), 5))
    ax1.plot(v, acc, "-o", color="#1f77b4", lw=1.8, ms=4, label="Точність, val_accuracy (%)")
    ax1.set(xlabel="Версія моделі", ylabel="Точність на тесті (%)",
            title="Динаміка версій глобальної моделі (сервер)")
    ax1.set_xticks(v, [f"v{x}" for x in v], rotation=45 if len(v) > 12 else 0, fontsize=8)
    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.plot(v, loss, "--s", color="#d62728", lw=1.4, ms=3.5, label="Середні локальні втрати, avg_local_loss")
    ax2.set_ylabel("Середні локальні втрати", color="#d62728")
    ax2.set_ylim(0, 1.45 * np.nanmax(loss) if np.isfinite(np.nanmax(loss)) else 1)
    # Participants and samples as a fixed row along the top, clear of both lines.
    for m in models:
        ax1.annotate(f"{m['participants_count']} кл.\n{m['total_samples']}", (m["version"], 1.0),
                     xycoords=("data", "axes fraction"), xytext=(0, -3), textcoords="offset points",
                     ha="center", va="top", fontsize=6, color="#444444")
    ax1.set_ylim(0, 112)
    ax1.set_yticks(range(0, 101, 20))
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, bbox_to_anchor=(1.0, -0.17 if len(v) > 12 else -0.11))
    ax1.text(0.0, -0.2 if len(v) > 12 else -0.14,
             "Підписи вгорі: кількість клієнтів (кл.) і загальна кількість вікон у кожній версії.",
             transform=ax1.transAxes, fontsize=8, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "01_prod_model_progression.png")
    plt.close(fig)


def chart_telemetry(logs):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    if not logs:
        for ax in axes:
            ax.text(0.5, 0.5, "Телеметрії ще немає", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        fig.savefig(OUT / "02_prod_telemetry_breakdown.png")
        plt.close(fig)
        return

    status = Counter(l["status"] for l in logs)
    names = sorted(status, key=lambda s: -status[s])
    bars = axes[0].bar([STATUS_UA.get(n, n) for n in names], [status[n] for n in names],
                       color=[STATUS_COLORS.get(n, "#7f7f7f") for n in names], width=0.55)
    axes[0].bar_label(bars, padding=2)
    axes[0].set(title="Результати надсилань", ylabel="Кількість надсилань")
    axes[0].tick_params(axis="x", labelsize=8)

    combos = Counter((l["platform"], l["input_mode"]) for l in logs)
    platforms = sorted({p for p, _ in combos})
    modes = sorted({m for _, m in combos})
    x = np.arange(len(platforms))
    w = 0.8 / max(len(modes), 1)
    mode_colors = {"sensor": "#2ca02c", "dataset": "#1f77b4"}
    for i, m in enumerate(modes):
        vals = [combos.get((p, m), 0) for p in platforms]
        b = axes[1].bar(x + (i - (len(modes) - 1) / 2) * w, vals, w, label=MODE_UA.get(m, m),
                        color=mode_colors.get(m, "#7f7f7f"))
        axes[1].bar_label(b, labels=[str(v) if v else "" for v in vals], padding=2)
    axes[1].set_xticks(x, platforms)
    axes[1].set(title="Надсилання за платформою та режимом", ylabel="Кількість надсилань",
                ylim=(0, 1.3 * max(combos.values())))
    axes[1].legend(title="Режим (input_mode)")

    times = defaultdict(list)
    for l in logs:
        if l["train_time_ms"] is not None:
            times[l["platform"]].append(l["train_time_ms"])
    tp = sorted(times)
    if tp:
        axes[2].boxplot([times[p] for p in tp], tick_labels=tp, widths=0.5, showfliers=False)
        rng = np.random.default_rng(0)
        for i, p in enumerate(tp, start=1):
            axes[2].scatter(i + rng.uniform(-0.12, 0.12, len(times[p])), times[p], s=10, alpha=0.6,
                            color=PLATFORM_COLORS.get(p, "#7f7f7f"), zorder=3)
            axes[2].annotate(f"медіана {np.median(times[p]):.1f} мс\nn={len(times[p])}",
                             (i, np.max(times[p])), xytext=(0, 6), textcoords="offset points",
                             ha="center", fontsize=8)
        axes[2].set_ylim(0, 1.25 * max(max(t) for t in times.values()))
    axes[2].set(title="Час локального навчання за платформою", ylabel="Час навчання, train_time_ms (мс)")
    fig.tight_layout()
    fig.savefig(OUT / "02_prod_telemetry_breakdown.png")
    plt.close(fig)


def chart_latest_confusion(version, cm, acc):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = common.plot_confusion(ax, cm, f"Модель v{version} на global_test.npz (точність {100 * acc:.1f}%)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=lambda v, _: f"{100 * v:.0f}%")
    fig.tight_layout()
    fig.savefig(OUT / "03_prod_latest_confusion_matrix.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Read-only analytics for the production database")
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "server" / "federative_har.db")
    args = parser.parse_args()

    if not args.db.is_file():
        print(f"no database at {args.db}; start the server and run a round first")
        return 0

    common.setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    conn = connect_ro(args.db)
    try:
        models = fetch(conn, "SELECT version, file_path, sha256, participants_count, total_samples, "
                             "avg_local_loss, val_accuracy, created_at FROM model_versions ORDER BY version")
        logs = fetch(conn, "SELECT round_version, client_id, platform, input_mode, sample_count, local_loss, "
                           "train_time_ms, status, created_at FROM telemetry_logs ORDER BY id")
        n_submissions = conn.execute("SELECT COUNT(*) FROM round_submissions").fetchone()[0]
    finally:
        conn.close()

    if not models:
        print("database has no model versions yet")
        return 0

    chart_progression(models)
    chart_telemetry(logs)

    latest = models[-1]
    path = model_path(latest)
    latest_eval = None
    if path.is_file():
        raw = path.read_bytes()
        weights = np.frombuffer(raw, dtype=np.float32)
        if weights.size != config.WEIGHTS_COUNT:
            print(f"{path.name} has {weights.size} floats, expected {config.WEIGHTS_COUNT}; skipping evaluation")
        else:
            X_te, y_te = common.load_split(DATA_DIR / "global_test.npz")
            acc, loss, pred = common.evaluate(weights.copy(), X_te, y_te)
            cm = common.confusion_matrix(y_te, pred)
            precision, recall, f1 = common.per_class_prf(cm)
            chart_latest_confusion(latest["version"], cm, acc)
            latest_eval = {
                "version": latest["version"],
                "file": path.name,
                "sha256_matches_db": hashlib.sha256(raw).hexdigest() == latest["sha256"],
                "accuracy": acc,
                "test_loss": loss,
                "db_val_accuracy": latest["val_accuracy"],
                "confusion_matrix": cm.tolist(),
                "precision": dict(zip(common.CLASS_NAMES, precision.tolist())),
                "recall": dict(zip(common.CLASS_NAMES, recall.tolist())),
                "f1": dict(zip(common.CLASS_NAMES, f1.tolist())),
                "macro_f1": float(f1.mean()),
            }
    else:
        print(f"{path} not found; skipping confusion matrix")

    accs = [m["val_accuracy"] for m in models if m["val_accuracy"] is not None]
    times = [l["train_time_ms"] for l in logs if l["train_time_ms"] is not None]
    summary = {
        "database": str(args.db),
        "model_versions": len(models),
        "latest_version": latest["version"],
        "round_submissions": n_submissions,
        "telemetry_rows": len(logs),
        "val_accuracy": {
            "v0": models[0]["val_accuracy"],
            "latest": latest["val_accuracy"],
            "best": max(accs) if accs else None,
            "best_version": max((m for m in models if m["val_accuracy"] is not None),
                                key=lambda m: m["val_accuracy"])["version"] if accs else None,
        },
        "models": [{k: m[k] for k in ("version", "participants_count", "total_samples",
                                      "avg_local_loss", "val_accuracy", "created_at")} for m in models],
        "status_counts": dict(Counter(l["status"] for l in logs)),
        "platform_input_mode_counts": {f"{p}/{m}": c for (p, m), c in
                                       Counter((l["platform"], l["input_mode"]) for l in logs).items()},
        "train_time_ms": {
            "median": float(np.median(times)) if times else None,
            "by_platform": {p: float(np.median([l["train_time_ms"] for l in logs
                                                if l["platform"] == p and l["train_time_ms"] is not None]))
                            for p in {l["platform"] for l in logs if l["train_time_ms"] is not None}},
        },
        "latest_model_evaluation": latest_eval,
    }
    (OUT / "prod_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    acc_txt = f"{latest_eval['accuracy']:.3f}" if latest_eval else "n/a"
    print(f"{len(models)} versions (v0..v{latest['version']}), {len(logs)} telemetry rows, "
          f"latest v{latest['version']} accuracy {acc_txt}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
