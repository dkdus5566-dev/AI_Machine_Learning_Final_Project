"""Vendetta: validation-only A/B and B/C temporal phase sensitivity analysis.

Install this file in final_project/scripts/ and run it with the project's ai_ml Python.
NO training and NO independent test videos are accessed or modified.
Load model weights from experiment_compare_mlp_cnn.py's actual checkpoint filenames.

Interpretation: replacing a third of the trajectory with a fixed/interpolated
pose is a diagnostic perturbation. It is NOT an in-distribution test, and
performance changes do not prove that a particular phase causes a prediction.
"""
from pathlib import Path
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F

from p3_train_mlp import ActionMLP
from experiment_compare_mlp_cnn import TemporalCNN

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
CHECKPOINT_DIR = ROOT / "results" / "experiments" / "mlp_vs_cnn"
OUT_DIR = ROOT / "results" / "experiments" / "phase_sensitivity"
CLASSES = ("A", "B", "C", "D")
CONDITIONS = ("full", "mask_start", "mask_middle", "mask_end")


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_dataset():
    X = np.load(DATA_DIR / "X_val.npy").astype(np.float32)
    y = np.load(DATA_DIR / "y_val.npy").astype(np.int64)
    if X.shape != (8, 30, 99) or y.shape != (8,):
        raise ValueError(f"Unexpected shapes: {X.shape}, {y.shape}")
    if not np.isfinite(X).all() or not np.isin(y, range(4)).all():
        raise ValueError("Invalid input data or labels")
    with (DATA_DIR / "dataset_metadata.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        val_entries = [r for r in csv.DictReader(f) if r["split"] == "val"]
    names = [r["filename"] for r in val_entries]
    if len(names) != len(y):
        raise ValueError("Number of validation metadata entries differs")
    for i, name in enumerate(names):
        if not name.startswith(CLASSES[int(y[i])] + "_val_"):
            raise ValueError(f"Filename/label mismatch: {name}")
    return X, y, names


def mask_trajectory(X, condition):
    """Mask a 10-frame phase, preserving input shape and unmasked times."""
    result = X.copy()
    if condition == "full":
        return result
    if condition == "mask_start":
        result[:, :10, :] = X[:, 10:11, :]
    elif condition == "mask_end":
        result[:, 20:, :] = X[:, 19:20, :]
    elif condition == "mask_middle":
        # Smooth linear interpolation between frame 9 and frame 20.
        left, right = X[:, 9:10, :], X[:, 20:21, :]
        for time_index in range(10, 20):
            alpha = (time_index - 9) / (20 - 9)
            result[:, time_index, :] = (
                (1.0 - alpha) * left[:, 0, :] + alpha * right[:, 0, :]
            )
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return result


def load_model(name):
    if name == "mlp":
        model = ActionMLP(input_size=30 * 99, num_classes=4)
    elif name == "cnn_1d":
        model = TemporalCNN()
    else:
        raise ValueError(name)
    path = CHECKPOINT_DIR / f"{name}_best.pth"
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Run scripts/experiment_compare_mlp_cnn.py first."
        )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def evaluate(model, data, labels):
    with torch.no_grad():
        logits = model(torch.from_numpy(data))
        probs = F.softmax(logits, dim=1).numpy()
        losses = F.cross_entropy(
            logits, torch.from_numpy(labels), reduction="none"
        ).numpy()
    guesses = probs.argmax(axis=1)
    return probs, losses, guesses


def pair_margin(probs, truth, pair):
    """True-class probability minus the alternative probability in pair."""
    a, b = pair
    indices = [i for i, value in enumerate(truth) if value in (a, b)]
    return float(np.mean([
        probs[i, truth[i]] - probs[i, b if truth[i] == a else a]
        for i in indices
    ]))


def main():
    X, y, names = read_dataset()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_summary, all_predictions = [], []

    for name in ("mlp", "cnn_1d"):
        model = load_model(name)
        full_probs, _, _ = evaluate(model, X, y)
        print(f"\n===== {name.upper()} =====")
        for condition in CONDITIONS:
            transformed = mask_trajectory(X, condition)
            probs, losses, guesses = evaluate(model, transformed, y)
            correct = int((guesses == y).sum())
            bc_idx = np.isin(y, [1, 2])
            ab_idx = np.isin(y, [0, 1])
            true_probs = probs[np.arange(len(y)), y]
            full_true = full_probs[np.arange(len(y)), y]
            row = {
                "model": name,
                "condition": condition,
                "correct_8": correct,
                "val_accuracy": float(correct / len(y)),
                "val_loss": float(losses.mean()),
                "mean_true_probability": float(true_probs.mean()),
                "mean_true_prob_change_vs_full": float((true_probs - full_true).mean()),
                "bc_correct_4": int((guesses[bc_idx] == y[bc_idx]).sum()),
                "bc_pair_margin": pair_margin(probs, y, (1, 2)),
                "ab_correct_4": int((guesses[ab_idx] == y[ab_idx]).sum()),
                "ab_pair_margin": pair_margin(probs, y, (0, 1)),
            }
            all_summary.append(row)
            print(
                f"{condition:12s} correct={correct}/8 "
                f"val_loss={row['val_loss']:.4f} "
                f"B/C={row['bc_correct_4']}/4 "
                f"B-C_margin={row['bc_pair_margin']:.4f} "
                f"A/B={row['ab_correct_4']}/4"
            )
            for i, filename in enumerate(names):
                order = np.argsort(probs[i])[::-1]
                actual, predicted = int(y[i]), int(guesses[i])
                competitor = None
                if actual in (1, 2):
                    competitor = 2 if actual == 1 else 1
                elif actual in (0, 1):
                    competitor = 1 if actual == 0 else 0
                pair_gap = (
                    float(probs[i, actual] - probs[i, competitor])
                    if competitor is not None else ""
                )
                all_predictions.append({
                    "model": name,
                    "condition": condition,
                    "filename": filename,
                    "actual": CLASSES[actual],
                    "predicted": CLASSES[predicted],
                    "correct": int(actual == predicted),
                    "true_probability": float(probs[i, actual]),
                    "true_probability_change_vs_full": float(
                        probs[i, actual] - full_probs[i, actual]
                    ),
                    "top1_top2_margin": float(probs[i, order[0]] - probs[i, order[1]]),
                    "target_pair_margin": pair_gap,
                    **{f"prob_{c}": float(probs[i, j]) for j, c in enumerate(CLASSES)},
                })

    save_csv(OUT_DIR / "summary.csv", all_summary)
    save_csv(OUT_DIR / "validation_predictions.csv", all_predictions)
    settings = {
        "purpose": "Validation-only temporal phase sensitivity: B/C and A/B",
        "data": "data/dataset/X_val.npy and y_val.npy (cropped, 8 validation videos)",
        "models": ["mlp_best.pth", "cnn_1d_best.pth"],
        "input_shape": [8, 30, 99],
        "phase_ranges_zero_based": {
            "start": [0, 9], "middle": [10, 19], "end": [20, 29]
        },
        "mask_start": "Repeat original pose at t=10 over t=0...9",
        "mask_middle": "Linearly interpolate t=10...19 between t=9 and t=20",
        "mask_end": "Repeat original pose at t=19 over t=20...29",
        "warning": "Masks create changed input distributions; diagnostic only. "
                   "Do not interpret as natural partially observed video accuracy.",
        "test_videos_used": False,
        "models_retrained": False,
    }
    (OUT_DIR / "experiment_settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSaved:", OUT_DIR / "summary.csv")
    print("Saved:", OUT_DIR / "validation_predictions.csv")
    print("No models retrained. No test videos accessed.")


if __name__ == "__main__":
    main()
