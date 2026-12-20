"""VENDETTA final *independent* test: 8 held-out videos, unchanged pipeline.

Place this script in final_project/scripts/ AFTER selecting your final model.
Run ONCE with the same ai_ml Python used for training. The script does NOT train,
change model weights, touch train/val arrays, or use test data for model selection.

Requires the existing project scripts:
    p1_create_cropped_keypoints.py  (CROP_BOX)
    experiment_crop_pose.py         (reader, writer)
    experiment_crop_final_selection.py (region)
    p1_create_raw_keypoints.py      (extract_3d_keypoints)
    p2_create_dataset.py            (load_raw_keypoints, create_sequence)
    p3_train_mlp.py                 (ActionMLP)
    experiment_compare_mlp_cnn.py  (TemporalCNN)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from experiment_crop_pose import reader, writer
from experiment_crop_final_selection import region
from p1_create_cropped_keypoints import CROP_BOX
from p1_create_raw_keypoints import extract_3d_keypoints
from p2_create_dataset import load_raw_keypoints, create_sequence
from p3_train_mlp import ActionMLP
from experiment_compare_mlp_cnn import TemporalCNN

ROOT = Path(__file__).resolve().parent.parent
TEST_VIDEOS = ROOT / "data" / "test_videos"
KEYPOINT_DIR = ROOT / "data" / "test_keypoints_cropped"
TEST_DATASET_DIR = ROOT / "data" / "test_dataset"
CHECKPOINT_DIR = ROOT / "results" / "experiments" / "mlp_vs_cnn"
OUTPUT_DIR = ROOT / "results" / "final_test"
CLASS_NAMES = ("A", "B", "C", "D")
LABELS = {name: i for i, name in enumerate(CLASS_NAMES)}
EXPECTED = {f"{name}_test_{i:02d}" for name in CLASS_NAMES for i in (1, 2)}
EXPECTED_CROP = (400, 162, 1200, 958)
EXPECTED_SOURCE_SIZE = (1858, 1080)  # width, height
FINAL_MODEL_NAME = "cnn_1d"  # selected BEFORE opening held-out videos


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot save an empty CSV: " + str(path))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def get_exact_test_paths() -> list[Path]:
    if not TEST_VIDEOS.is_dir():
        raise FileNotFoundError(f"Missing test video folder: {TEST_VIDEOS}")
    paths = sorted(p for p in TEST_VIDEOS.iterdir() if p.is_file())
    found = {p.stem for p in paths if p.suffix.lower() == ".mp4"}
    if found != EXPECTED or len(paths) != 8:
        raise ValueError(
            "Expected exactly eight .mp4 files, A_test_01 ... D_test_02.\n"
            f"Missing: {sorted(EXPECTED - found)}\nExtra: "
            f"{[p.name for p in paths if p.stem not in EXPECTED or p.suffix.lower() != '.mp4']}"
        )
    return sorted(paths)


def verify_checkpoint_paths() -> dict[str, Path]:
    paths = {name: CHECKPOINT_DIR / f"{name}_best.pth" for name in ("mlp", "cnn_1d")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen comparison checkpoints:\n" + "\n".join(missing))
    return paths


def crop_and_extract(video_path: Path, npz_dest: Path) -> tuple[float, int]:
    """Reproduce the training extraction route: crop -> lossless FFV1 -> p1 extractor.

    Imported `extract_3d_keypoints` preserves the training MediaPipe settings
    and (x, -y, z) world-landmark coordinate convention.
    """
    x1, y1, x2, y2 = CROP_BOX
    with TemporaryDirectory(prefix="vendetta_test_") as tmp:
        temp = Path(tmp)
        cropped_path = temp / f"{video_path.stem}.mkv"
        with reader(video_path) as cap:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps <= 0 or frame_count < 2:
                raise ValueError(f"Invalid video FPS or length: {video_path.name}")
            decoded = 0
            with writer(cropped_path, "FFV1", fps, (x2 - x1, y2 - y1)) as dst:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[:2] != (EXPECTED_SOURCE_SIZE[1], EXPECTED_SOURCE_SIZE[0]):
                        raise ValueError(
                            f"Unexpected resolution {frame.shape} in {video_path.name}. "
                            "Do not change the crop after final model selection."
                        )
                    patch = region(frame, CROP_BOX)
                    if patch.shape != (y2 - y1, x2 - x1, 3):
                        raise ValueError(f"Crop size incorrect: {patch.shape}")
                    dst.write(np.ascontiguousarray(patch))
                    decoded += 1
            if decoded != frame_count:
                raise ValueError(f"Frame count mismatch {decoded} != {frame_count}: {video_path.name}")
        # Use exactly the same extractor as for the train/validation cropped files.
        extract_3d_keypoints(cropped_path, temp, video_path.stem)
        extracted = temp / f"{video_path.stem}.npz"
        if not extracted.is_file():
            raise RuntimeError(f"No NPZ generated for {video_path.name}")
        # Validate BEFORE persisting; do not silently accept empty or malformed NPZ.
        frame_numbers, motion = load_raw_keypoints(extracted)
        _ = create_sequence(frame_numbers, motion, fps, frame_count)
        KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)
        if npz_dest.exists():
            raise FileExistsError(
                f"Existing test NPZ: {npz_dest}. Remove only after verifying provenance; "
                "do not silently overwrite it."
            )
        npz_dest.write_bytes(extracted.read_bytes())
        return fps, frame_count


def load_test_sequence(video_path: Path) -> tuple[np.ndarray, dict]:
    npz_path = KEYPOINT_DIR / f"{video_path.stem}.npz"
    with reader(video_path) as cap:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0 or total_frames < 2:
        raise ValueError("Unreadable test video: " + str(video_path))
    if not npz_path.exists():
        crop_and_extract(video_path, npz_path)
    else:
        print(f"Reusing extracted NPZ (not re-extracting): {npz_path.name}")
    frame_numbers, motion = load_raw_keypoints(npz_path)
    sequence = create_sequence(frame_numbers, motion, fps, total_frames)
    detected_count = len(frame_numbers)
    if sequence.shape != (30, 99) or not np.isfinite(sequence).all():
        raise ValueError(f"Unexpected test sequence shape/data: {video_path.name} {sequence.shape}")
    quality = {
        "filename": video_path.name,
        "fps": fps,
        "total_frames": total_frames,
        "detected_frames": detected_count,
        "missing_frames": total_frames - detected_count,
        "detection_rate": detected_count / total_frames,
        "interpolation_used": int(detected_count < total_frames),
        "source_sha256": sha256(video_path),
        "npz_sha256": sha256(npz_path),
    }
    return sequence, quality


def load_frozen_model(name: str, ckpt_path: Path) -> torch.nn.Module:
    model = (ActionMLP(input_size=30 * 99, num_classes=4)
             if name == "mlp" else TemporalCNN())
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def evaluate(name: str, model: torch.nn.Module, xx: np.ndarray,
             yy: np.ndarray, names: list[str]):
    with torch.no_grad():
        logits = model(torch.from_numpy(xx))
        probabilities = torch.softmax(logits, dim=1).numpy()
        losses = F.cross_entropy(logits, torch.from_numpy(yy), reduction="none").numpy()
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((4, 4), dtype=np.int64)
    rows = []
    for i, filename in enumerate(names):
        truth, prediction = int(yy[i]), int(predictions[i])
        confusion[truth, prediction] += 1
        order = np.argsort(probabilities[i])[::-1]
        row = {
            "model": name,
            "filename": filename,
            "actual": CLASS_NAMES[truth],
            "predicted": CLASS_NAMES[prediction],
            "correct": int(truth == prediction),
            "confidence": float(probabilities[i, prediction]),
            "true_class_probability": float(probabilities[i, truth]),
            "margin": float(probabilities[i, order[0]] - probabilities[i, order[1]]),
            "sample_loss": float(losses[i]),
        }
        for j, label in enumerate(CLASS_NAMES):
            row[f"prob_{label}"] = float(probabilities[i, j])
        rows.append(row)
    summary = {
        "model": name,
        "selected_before_test": int(name == FINAL_MODEL_NAME),
        "n_test": int(len(yy)),
        "n_correct": int((predictions == yy).sum()),
        "test_accuracy": float((predictions == yy).mean()),
        "test_loss": float(losses.mean()),
        "mean_true_class_probability": float(probabilities[np.arange(len(yy)), yy].mean()),
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    return summary, rows, confusion


def main():
    if tuple(CROP_BOX) != EXPECTED_CROP:
        raise ValueError(f"CROP_BOX changed from the frozen training config: {CROP_BOX}")
    paths = get_exact_test_paths()
    checkpoints = verify_checkpoint_paths()
    # Exact duplicates can be caught through hashes. This does NOT prove
    # different sessions/camera setups, which must be documented separately.
    train_files = sorted((ROOT / "data" / "raw_videos").glob("*.mp4"))
    train_hashes = {sha256(p) for p in train_files}
    test_hashes = [sha256(p) for p in paths]
    if len(set(test_hashes)) != 8 or any(h in train_hashes for h in test_hashes):
        raise ValueError("Some test videos are byte-for-byte duplicated in train/test. Stop evaluation.")

    KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    xx_list, yy_list, names, quality = [], [], [], []
    print("=== FROZEN EVALUATION PROTOCOL ===")
    print("Final model: CNN 1D (selected before test)")
    print("Comparison baseline: MLP (reported for context, not model selection)")
    print("Crop:", CROP_BOX)
    print("Test videos:", len(paths))
    print("Existing train/val files and checkpoints will NOT be modified.\n")
    for index, video_path in enumerate(paths, 1):
        print(f"[{index}/8] Extract/prepare {video_path.name}", flush=True)
        sequence, row = load_test_sequence(video_path)
        xx_list.append(sequence)
        yy_list.append(LABELS[video_path.stem.split("_")[0]])
        names.append(video_path.name)
        quality.append(row)
        print(f"    poses: {row['detected_frames']}/{row['total_frames']} "
              f"({100 * row['detection_rate']:.2f}%), missing {row['missing_frames']}")

    xx = np.asarray(xx_list, dtype=np.float32)
    yy = np.asarray(yy_list, dtype=np.int64)
    if xx.shape != (8, 30, 99) or yy.shape != (8,):
        raise ValueError(f"Unexpected test shapes: {xx.shape} {yy.shape}")
    np.save(TEST_DATASET_DIR / "X_test.npy", xx)
    np.save(TEST_DATASET_DIR / "y_test.npy", yy)
    save_csv(OUTPUT_DIR / "pose_quality.csv", quality)

    summaries, predictions = [], []
    for name in ("mlp", "cnn_1d"):
        model = load_frozen_model(name, checkpoints[name])
        result, rows, matrix = evaluate(name, model, xx, yy, names)
        summaries.append(result)
        predictions.extend(rows)
        with (OUTPUT_DIR / f"{name}_confusion_matrix.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            w = csv.writer(f)
            w.writerow(["actual/predicted", *CLASS_NAMES])
            for label, values in zip(CLASS_NAMES, matrix):
                w.writerow([label, *map(int, values)])

    save_csv(OUTPUT_DIR / "summary.csv", summaries)
    save_csv(OUTPUT_DIR / "test_predictions.csv", predictions)
    protocol = {
        "final_model_selected_before_test": FINAL_MODEL_NAME,
        "final_model_checkpoint": str(checkpoints[FINAL_MODEL_NAME].relative_to(ROOT)),
        "baseline_checkpoint": str(checkpoints["mlp"].relative_to(ROOT)),
        "checkpoint_sha256": {name: sha256(path) for name, path in checkpoints.items()},
        "crop_box": list(CROP_BOX),
        "input_shape": [30, 99],
        "labels": LABELS,
        "test_videos": names,
        "train_val_unchanged": True,
        "no_model_training": True,
        "model_selection_uses_test_results": False,
        "test_video_hashes": dict(zip(names, test_hashes)),
        "note": "Hash comparison checks exact duplicate files only; distinct recording sessions must be documented from collection records.",
    }
    (OUTPUT_DIR / "evaluation_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== FINAL INDEPENDENT TEST ===")
    for result in summaries:
        print(f"{result['model']:8s} correct={result['n_correct']}/8 "
              f"accuracy={result['test_accuracy']:.3f} "
              f"test_loss={result['test_loss']:.4f} "
              f"params={result['parameter_count']:,}")
    print("Saved:", OUTPUT_DIR)
    print("This does NOT retroactively change the final-model choice.")


if __name__ == "__main__":
    main()
