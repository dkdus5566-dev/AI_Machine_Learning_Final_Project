
from pathlib import Path
import json
import csv
import re

import cv2
import numpy as np


# ==========================================
# 1. 기본 설정
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "raw_keypoints_cropped"
VIDEO_DIR = ROOT / "data" / "raw_videos"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30

LABELS = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. 원본 영상 정보 확인
# ==========================================

def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    if fps <= 0 or total_frames <= 0:
        raise ValueError(f"Invalid video metadata: {video_path}")

    return fps, total_frames


# ==========================================
# 3. NPZ 관절 데이터 불러오기
# ==========================================

def load_raw_keypoints(npz_path):
    with np.load(npz_path, allow_pickle=True) as file:
        data = np.asarray(file["data"], dtype=np.float64)

    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError(f"Invalid NPZ shape: {npz_path}")

    if len(data) == 0 or not np.isfinite(data).all():
        raise ValueError(f"Empty or invalid NPZ: {npz_path}")

    # frame, landmark 기준 정렬
    order = np.lexsort((data[:, 1], data[:, 0]))
    data = data[order]

    frame_numbers = data[:, 0].astype(np.int64)
    joint_numbers = data[:, 1].astype(np.int64)

    if not np.array_equal(frame_numbers, data[:, 0]):
        raise ValueError(f"Invalid frame IDs: {npz_path}")

    if not np.array_equal(joint_numbers, data[:, 1]):
        raise ValueError(f"Invalid joint IDs: {npz_path}")

    unique_frames, counts = np.unique(
        frame_numbers, return_counts=True
    )

    if not np.all(counts == 33):
        raise ValueError(f"Incomplete landmarks: {npz_path}")

    grouped = data.reshape(len(unique_frames), 33, 6)

    if not np.all(
        grouped[:, :, 1] == np.arange(33)[None, :]
    ):
        raise ValueError(f"Invalid joint order: {npz_path}")

    motion = grouped[:, :, 2:5]

    return unique_frames, motion


# ==========================================
# 4. 시간축 보존 및 30프레임 생성
# ==========================================

def create_sequence(frame_numbers, motion, fps, total_frames):
    if len(frame_numbers) < 2:
        raise ValueError("At least two detected frames required")

    if frame_numbers[0] < 0 or frame_numbers[-1] >= total_frames:
        raise ValueError("Frame ID outside video range")

    # 원본 프레임 번호를 실제 시간으로 변환
    source_times = frame_numbers / fps

    # 전체 영상의 시작부터 끝까지 30개 시점 선택
    target_times = np.linspace(
        0,
        (total_frames - 1) / fps,
        SEQ_LENGTH
    )

    # (T, 33, 3) -> (T, 99)
    flat_motion = motion.reshape(len(frame_numbers), 99)

    result = np.zeros((SEQ_LENGTH, 99), dtype=np.float32)

    # 관절 좌표별 선형 보간
    for j in range(99):
        result[:, j] = np.interp(
            target_times,
            source_times,
            flat_motion[:, j]
        )

    if not np.isfinite(result).all():
        raise ValueError("NaN or Inf in generated sequence")

    return result


# ==========================================
# 5. 누락 프레임 분석
# ==========================================

def get_missing_stats(frame_numbers, total_frames):
    detected = np.zeros(total_frames, dtype=bool)
    detected[frame_numbers] = True

    missing_count = int((~detected).sum())

    longest_gap = 0
    current_gap = 0

    for is_detected in detected:
        if is_detected:
            current_gap = 0
        else:
            current_gap += 1
            longest_gap = max(longest_gap, current_gap)

    return missing_count, longest_gap


# ==========================================
# 6. 데이터셋 생성
# ==========================================

def build_dataset():
    paths = sorted(INPUT_DIR.glob("*.npz"))

    if len(paths) != 32:
        raise RuntimeError(
            f"Expected 32 NPZ files, found {len(paths)}"
        )

    X = {"train": [], "val": []}
    y = {"train": [], "val": []}

    counts = {
        (cls, split): 0
        for cls in LABELS
        for split in ("train", "val")
    }

    metadata = []

    pattern = re.compile(
        r"^([ABCD])_(train|val)_(\d+)$"
    )

    for path in paths:
        match = pattern.fullmatch(path.stem)

        if match is None:
            raise ValueError(f"Unexpected filename: {path.name}")

        cls, split, _ = match.groups()

        video_path = VIDEO_DIR / (path.stem + ".mp4")

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        fps, total_frames = get_video_info(video_path)

        frame_numbers, motion = load_raw_keypoints(path)

        sequence = create_sequence(
            frame_numbers,
            motion,
            fps,
            total_frames
        )

        missing, longest_gap = get_missing_stats(
            frame_numbers, total_frames
        )

        X[split].append(sequence)
        y[split].append(LABELS[cls])

        counts[(cls, split)] += 1

        metadata.append({
            "filename": path.name,
            "class": cls,
            "split": split,
            "fps": fps,
            "total_frames": total_frames,
            "detected_frames": len(frame_numbers),
            "missing_frames": missing,
            "longest_missing_gap": longest_gap,
            "interpolation_used": missing > 0,
        })

        print(
            f"{path.name}: {split}, "
            f"frames={total_frames}, "
            f"detected={len(frame_numbers)}, "
            f"missing={missing}"
        )

    # 클래스별 영상 수 검증
    for cls in LABELS:
        if counts[(cls, "train")] != 6:
            raise RuntimeError(f"Invalid train count: {cls}")

        if counts[(cls, "val")] != 2:
            raise RuntimeError(f"Invalid val count: {cls}")

    # 배열 생성
    X_train = np.asarray(X["train"], dtype=np.float32)
    X_val = np.asarray(X["val"], dtype=np.float32)
    y_train = np.asarray(y["train"], dtype=np.int64)
    y_val = np.asarray(y["val"], dtype=np.int64)

    # 최종 크기 검증
    assert X_train.shape == (24, 30, 99)
    assert X_val.shape == (8, 30, 99)
    assert y_train.shape == (24,)
    assert y_val.shape == (8,)

    # 기존 MLP 호환 파일 저장
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(LABELS, f, ensure_ascii=False, indent=2)

    # 영상별 처리 내역 저장
    with open(
        OUTPUT_DIR / "dataset_metadata.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=metadata[0].keys()
        )
        writer.writeheader()
        writer.writerows(metadata)

    print("\n=== DATASET CREATED ===")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels:", LABELS)
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    build_dataset()
