"""Vendetta motion classification: whole sequence vs single-frame ablation.

Place in final_project/scripts/, then run from any working directory:
  python scripts/experiment_temporal_ablation.py

No test set is loaded, and existing checkpoints and datasets are left untouched.
"""
from pathlib import Path
import csv
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "results" / "experiments" / "temporal_ablation"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001
CLASS_NAMES = ("A", "B", "C", "D")


def load_val_names(y_val):
    metadata_path = DATA / "dataset_metadata.csv"
    if not metadata_path.exists():
        return [f"val_index_{i}" for i in range(len(y_val))]
    with metadata_path.open(encoding="utf-8-sig", newline="") as file:
        names = [row["filename"] for row in csv.DictReader(file)
                 if row["split"] == "val"]
    if len(names) != len(y_val):
        raise ValueError("Validation metadata count mismatch")
    for i, name in enumerate(names):
        if name[0] != CLASS_NAMES[int(y_val[i])]:
            raise ValueError(f"Validation order mismatch: {name}")
    return names


def load_data():
    X_train = np.load(DATA / "X_train.npy").astype(np.float32)
    y_train = np.load(DATA / "y_train.npy").astype(np.int64)
    X_val = np.load(DATA / "X_val.npy").astype(np.float32)
    y_val = np.load(DATA / "y_val.npy").astype(np.int64)
    if (X_train.shape, X_val.shape, y_train.shape, y_val.shape) != (
        (24, 30, 99), (8, 30, 99), (24,), (8,)
    ):
        raise ValueError("Unexpected data shapes; check p2 dataset outputs")
    if (not np.isfinite(X_train).all() or not np.isfinite(X_val).all()
            or not np.isin(y_train, range(4)).all()
            or not np.isin(y_val, range(4)).all()):
        raise ValueError("Non-finite inputs or invalid labels")
    return X_train, y_train, X_val, y_val


def transform(X, mode):
    if mode == "whole_30":
        return np.ascontiguousarray(X.copy())
    if mode == "single_center":
        # Zero temporal variation: repeat the middle posture across 30 positions.
        return np.ascontiguousarray(np.repeat(X[:, 15:16, :], 30, axis=1))
    raise ValueError(mode)


def train_one(mode, X_train, y_train, X_val, y_val, val_names):
    # Identical architecture, initialization, shuffle order, and hyperparameters.
    torch.manual_seed(SEED)
    torch_device = torch.device("cpu")
    model = ActionMLP(input_size=30 * 99, num_classes=4).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(transform(X_train, mode)),
                      torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE, shuffle=True, generator=generator
    )
    val_x = torch.from_numpy(transform(X_val, mode))
    val_y = torch.from_numpy(y_val)

    best_acc = -1.0
    best_loss = float("inf")
    best_epoch = None
    history = []
    checkpoint = OUT / f"{mode}_mlp.pth"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        for xx, yy in train_loader:
            optimizer.zero_grad()
            logits = model(xx)
            loss = criterion(logits, yy)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yy)
            total_correct += int((logits.argmax(1) == yy).sum().item())
        train_loss = total_loss / len(y_train)
        train_acc = total_correct / len(y_train)

        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            val_loss = float(criterion(logits, val_y).item())
            val_acc = float((logits.argmax(1) == val_y).float().mean().item())

        history.append({"mode": mode, "epoch": epoch,
                        "train_acc": train_acc, "train_loss": train_loss,
                        "val_acc": val_acc, "val_loss": val_loss})

        # Tie: choose lower validation loss. Same rule for both conditions.
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            torch.save(model.state_dict(), checkpoint)

        print(f"{mode:14s} Epoch {epoch:02d}/{EPOCHS} | "
              f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} "
              f"val_loss={val_loss:.4f}")

    best_model = ActionMLP(input_size=30 * 99, num_classes=4)
    best_model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    best_model.eval()
    with torch.no_grad():
        probs = torch.softmax(best_model(val_x), dim=1).numpy()
    pred = probs.argmax(axis=1)

    summary = {"mode": mode, "best_epoch": best_epoch,
               "val_acc": best_acc, "val_loss": best_loss,
               "mean_true_prob": float(probs[np.arange(8), y_val].mean()),
               "parameter_count": sum(p.numel() for p in best_model.parameters())}
    prediction_rows = []
    for i in range(len(y_val)):
        order = np.argsort(probs[i])[::-1]
        row = {"mode": mode, "val_index": i, "filename": val_names[i],
               "actual": CLASS_NAMES[y_val[i]],
               "predicted": CLASS_NAMES[pred[i]],
               "correct": int(pred[i] == y_val[i]),
               "true_prob": float(probs[i, y_val[i]]),
               "margin": float(probs[i, order[0]] - probs[i, order[1]])}
        row.update({f"prob_{cls}": float(probs[i, j])
                    for j, cls in enumerate(CLASS_NAMES)})
        prediction_rows.append(row)
    return summary, history, prediction_rows


def save_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    X_train, y_train, X_val, y_val = load_data()
    val_names = load_val_names(y_val)
    summaries, history, predictions = [], [], []
    for mode in ("whole_30", "single_center"):
        summary, h, p = train_one(mode, X_train, y_train, X_val, y_val, val_names)
        summaries.append(summary)
        history.extend(h)
        predictions.extend(p)
    save_csv(OUT / "summary.csv", summaries)
    save_csv(OUT / "epoch_history.csv", history)
    save_csv(OUT / "validation_predictions.csv", predictions)
    with open(OUT / "experiment_settings.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                   "learning_rate": LEARNING_RATE,
                   "architecture": "p3_train_mlp.ActionMLP (4 classes)",
                   "selection": "highest val accuracy, then lower val loss",
                   "single_center": "frame index 15 repeated 30 times",
                   "test_used": False}, f, indent=2)
    print("\n=== TEMPORAL ABLATION COMPARISON ===")
    for row in summaries:
        print(f"{row['mode']:14s} | best_epoch={row['best_epoch']:2d} | "
              f"val_acc={row['val_acc']:.3f} | "
              f"val_loss={row['val_loss']:.4f} | "
              f"mean_true_prob={row['mean_true_prob']:.4f}")
    print("Saved:", OUT)
    print("Original data/dataset and checkpoints/best_mlp.pth were not modified.")


if __name__ == "__main__":
    main()
