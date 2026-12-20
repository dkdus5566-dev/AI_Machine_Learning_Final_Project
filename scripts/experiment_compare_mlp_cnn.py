"""Vendetta: controlled comparison of baseline MLP versus a temporal 1D CNN.

Copy into final_project/scripts/ and run with your ai_ml Python interpreter.
Uses *only* data/dataset/{X,y}_{train,val}.npy. Does not read test data.
Does not modify the existing checkpoints/best_mlp.pth.
"""
from pathlib import Path
import csv
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
OUT_DIR = ROOT / "results" / "experiments" / "mlp_vs_cnn"
SEED = 42
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NAMES = ("A", "B", "C", "D")


class TemporalCNN(nn.Module):
    """1D convolutions across time; coordinate channels are the 99 pose features."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(99, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(128 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        # The original array has shape (batch, time=30, features=99).
        return self.network(x.transpose(1, 2))


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_data():
    arrays = {}
    for name in ("X_train", "y_train", "X_val", "y_val"):
        arrays[name] = np.load(DATA_DIR / (name + ".npy"))
    xt = arrays["X_train"].astype(np.float32)
    yt = arrays["y_train"].astype(np.int64)
    xv = arrays["X_val"].astype(np.float32)
    yv = arrays["y_val"].astype(np.int64)
    if (xt.shape, yt.shape, xv.shape, yv.shape) != (
        (24, 30, 99), (24,), (8, 30, 99), (8,)
    ):
        raise ValueError("Unexpected dataset shapes. Inspect p2 results.")
    if not (np.isfinite(xt).all() and np.isfinite(xv).all()):
        raise ValueError("Non-finite input data")
    if not (np.isin(yt, range(4)).all() and np.isin(yv, range(4)).all()):
        raise ValueError("Unexpected class labels")
    with (DATA_DIR / "dataset_metadata.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        entries = list(csv.DictReader(f))
    val_names = [r["filename"] for r in entries if r["split"] == "val"]
    if len(val_names) != len(yv):
        raise ValueError("Validation metadata order/count mismatch")
    for index, name in enumerate(val_names):
        if not name.startswith(NAMES[int(yv[index])] + "_val_"):
            raise ValueError("Validation label vs filename mismatch: " + name)
    return xt, yt, xv, yv, val_names


def evaluate(model, xx, yy):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(xx))
        probabilities = torch.softmax(logits, dim=1).numpy()
        loss = nn.functional.cross_entropy(
            logits, torch.from_numpy(yy), reduction="none"
        ).numpy()
    guesses = probabilities.argmax(axis=1)
    return (float((guesses == yy).mean()), float(loss.mean()),
            probabilities, guesses)


def train_one(name, factory, xt, yt, xv, yv, val_names):
    torch.manual_seed(SEED)
    model = factory().cpu()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xt), torch.from_numpy(yt)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    best_acc, best_loss, best_epoch = -1., float("inf"), None
    checkpoint = OUT_DIR / (name + "_best.pth")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        train_acc, train_loss, _, _ = evaluate(model, xt, yt)
        val_acc, val_loss, _, _ = evaluate(model, xv, yv)
        history.append({"model": name, "epoch": epoch,
                        "train_acc": train_acc, "train_loss": train_loss,
                        "val_acc": val_acc, "val_loss": val_loss})
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"{name:10s} epoch={epoch:02d}/{EPOCHS} "
              f"train={train_acc:.3f} val={val_acc:.3f} loss={val_loss:.4f}")

    best = factory().cpu()
    best.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    train_acc, train_loss, _, _ = evaluate(best, xt, yt)
    val_acc, val_loss, probs, guesses = evaluate(best, xv, yv)
    summary = {
        "model": name, "best_epoch": best_epoch, "train_acc": train_acc,
        "val_acc": val_acc, "val_loss": val_loss,
        "mean_true_prob": float(probs[np.arange(len(yv)), yv].mean()),
        "parameter_count": sum(p.numel() for p in best.parameters()),
    }
    predictions = []
    confusion = np.zeros((4, 4), dtype=np.int64)
    for i, fname in enumerate(val_names):
        true, pred = int(yv[i]), int(guesses[i])
        confusion[true, pred] += 1
        order = np.argsort(probs[i])[::-1]
        row = {
            "model": name, "filename": fname, "actual": NAMES[true],
            "predicted": NAMES[pred], "correct": int(true == pred),
            "true_prob": float(probs[i, true]),
            "margin": float(probs[i, order[0]] - probs[i, order[1]]),
        }
        row.update({f"prob_{label}": float(probs[i, j])
                    for j, label in enumerate(NAMES)})
        predictions.append(row)
    return summary, history, predictions, confusion


def main():
    xt, yt, xv, yv, val_names = load_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = {
        "mlp": lambda: ActionMLP(input_size=30 * 99, num_classes=4),
        "cnn_1d": TemporalCNN,
    }
    summaries, histories, predictions = [], [], []
    for name, factory in models.items():
        summary, history, pred, confusion = train_one(
            name, factory, xt, yt, xv, yv, val_names
        )
        summaries.append(summary)
        histories.extend(history)
        predictions.extend(pred)
        with (OUT_DIR / f"{name}_confusion_matrix.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["actual/predicted", *NAMES])
            for label, line in zip(NAMES, confusion):
                writer.writerow([label, *map(int, line)])
    save_csv(OUT_DIR / "summary.csv", summaries)
    save_csv(OUT_DIR / "epoch_history.csv", histories)
    save_csv(OUT_DIR / "validation_predictions.csv", predictions)
    settings = {
        "data": "data/dataset (cropped, 24 train/8 validation)",
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "optimizer": "Adam",
        "loss": "CrossEntropyLoss", "selection": "highest validation accuracy, then lowest validation loss",
        "architecture_note": "Different parameter counts are recorded; this is an architecture comparison, not a parameter-matched study.",
        "test_used": False,
    }
    (OUT_DIR / "experiment_settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== MLP VS CNN COMPARISON ===")
    for s in summaries:
        print(f"{s['model']:10s} best_epoch={s['best_epoch']:02d} "
              f"train={s['train_acc']:.3f} val={s['val_acc']:.3f} "
              f"val_loss={s['val_loss']:.4f} params={s['parameter_count']:,}")
    print("Saved:", OUT_DIR)
    print("Test videos and original checkpoint were NOT used or modified.")


if __name__ == "__main__":
    main()
