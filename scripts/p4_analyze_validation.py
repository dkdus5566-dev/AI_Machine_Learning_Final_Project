
from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn.functional as F

from p3_train_mlp import ActionMLP


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
OUTPUT_DIR = ROOT / "results" / "model_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["A", "B", "C", "D"]


def main():
    # 1. 검증 데이터 불러오기
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    # 2. 영상 이름 불러오기
    with open(
        DATA_DIR / "dataset_metadata.csv",
        "r",
        encoding="utf-8-sig"
    ) as f:
        metadata = [
            row for row in csv.DictReader(f)
            if row["split"] == "val"
        ]

    if len(metadata) != len(y_val):
        raise ValueError("Metadata and validation count mismatch")

    # 3. 학습된 모델 불러오기
    model = ActionMLP(num_classes=4)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # 4. 예측
    with torch.no_grad():
        X = torch.tensor(X_val, dtype=torch.float32)
        y = torch.tensor(y_val, dtype=torch.long)

        logits = model(X)
        probabilities = F.softmax(logits, dim=1).numpy()

        losses = F.cross_entropy(
            logits, y, reduction="none"
        ).numpy()

    predictions = probabilities.argmax(axis=1)

    # 5. 혼동 행렬
    confusion = np.zeros((4, 4), dtype=int)

    results = []

    print("\n=== VALIDATION PREDICTIONS ===")

    for i in range(len(y_val)):
        actual = int(y_val[i])
        predicted = int(predictions[i])

        confusion[actual, predicted] += 1

        ranking = np.argsort(probabilities[i])[::-1]

        confidence = float(probabilities[i, predicted])
        true_probability = float(probabilities[i, actual])
        second_probability = float(
            probabilities[i, ranking[1]]
        )
        margin = confidence - second_probability

        filename = metadata[i]["filename"]

        row = {
            "filename": filename,
            "actual": CLASSES[actual],
            "predicted": CLASSES[predicted],
            "correct": actual == predicted,
            "confidence": round(confidence, 6),
            "true_class_probability": round(
                true_probability, 6
            ),
            "margin": round(margin, 6),
            "loss": round(float(losses[i]), 6),
        }

        for j, name in enumerate(CLASSES):
            row[f"prob_{name}"] = round(
                float(probabilities[i, j]), 6
            )

        results.append(row)

        print(
            f"{filename:18s} | "
            f"True={CLASSES[actual]} "
            f"Pred={CLASSES[predicted]} | "
            f"Confidence={confidence:.4f} | "
            f"Margin={margin:.4f}"
        )

    # 6. CSV 저장
    result_path = OUTPUT_DIR / "baseline_val_predictions.csv"

    with open(
        result_path, "w",
        newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    matrix_path = OUTPUT_DIR / "baseline_confusion_matrix.csv"

    with open(
        matrix_path, "w",
        newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["Actual / Pred"] + CLASSES)

        for i, name in enumerate(CLASSES):
            writer.writerow(
                [name] + confusion[i].tolist()
            )

    # 7. 요약
    accuracy = float(np.mean(predictions == y_val))
    mean_loss = float(np.mean(losses))

    print("\n=== SUMMARY ===")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation loss:     {mean_loss:.4f}")

    print("\nConfusion Matrix:")
    print(confusion)

    print("\n=== B / C ANALYSIS ===")

    for class_name in ["B", "C"]:
        selected = [
            r for r in results
            if r["actual"] == class_name
        ]

        avg_confidence = np.mean([
            r["true_class_probability"]
            for r in selected
        ])

        print(
            f"{class_name}: "
            f"Mean true-class probability = "
            f"{avg_confidence:.4f}"
        )

    print("\nSaved:")
    print(result_path)
    print(matrix_path)


if __name__ == "__main__":
    main()
