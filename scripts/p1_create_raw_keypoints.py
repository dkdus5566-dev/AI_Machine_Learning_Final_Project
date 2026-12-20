"""Extract Assignment 3 BlazePose rows from local train and validation videos."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
mp_pose = mp.solutions.pose


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name=None):
    video_path = Path(video_path)
    out_path = Path(dir_path) / f"{name or video_path.stem}.npz"
    cap = cv2.VideoCapture(str(video_path))
    pose_rows = []
    missing_frames = []
    frame_idx = 0
    detected_frames = 0

    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video: {video_path}")
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Tracking state belongs to a single video.
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose_model:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose_model.process(rgb)
                world = res.pose_world_landmarks
                if world and len(world.landmark) == 33:
                    for i, lm in enumerate(world.landmark):
                        # Assignment 3 column order and Unity-style Y axis.
                        pose_rows.append((frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility))
                    detected_frames += 1
                else:
                    missing_frames.append(frame_idx)
                frame_idx += 1
    finally:
        cap.release()

    total_frames = max(frame_idx, reported_frames)
    ratio = detected_frames / total_frames if total_frames else 0.0
    print(f"{video_path.name}: frames={total_frames}, decoded={frame_idx}, "
          f"detected={detected_frames} ({ratio:.1%})")
    if missing_frames:
        print("  No complete pose (0-based frames):", ", ".join(map(str, missing_frames)))
    if frame_idx < reported_frames:
        print(f"  WARNING: Video ended before reported frame count. "
              f"Unread frames (0-based): {frame_idx}..{reported_frames - 1}")
    if not pose_rows:
        print("  WARNING: No pose detected. No NPZ saved.")
        return False

    # Publish only a complete archive so interrupted writes can be retried.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("wb") as output:
            np.savez(output, data=np.asarray(pose_rows, dtype=np.float64))
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"  Saved: {out_path}")
    return True


def main():
    if not RAW_VIDEO_DIR.is_dir():
        print(f"ERROR: Input directory does not exist: {RAW_VIDEO_DIR}")
        return 1
    videos = sorted(
        (p for p in RAW_VIDEO_DIR.iterdir() if p.suffix.lower() == ".mp4" and p.is_file()),
        key=lambda p: p.name.casefold(),
    )
    succeeded = failed = skipped = 0
    for video_path in videos:
        out_path = RAW_KEYPOINT_DIR / video_path.with_suffix(".npz").name
        try:
            if out_path.is_file():
                print(f"{video_path.name}: skipped (already exists): {out_path}")
                skipped += 1
                continue
            if extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR):
                succeeded += 1
            else:
                failed += 1
        except Exception as exc:
            print(f"ERROR: {video_path.name}: {exc}")
            failed += 1

    print(f"Found={len(videos)}, processed={succeeded + failed}, "
          f"succeeded={succeeded}, failed={failed}, skipped={skipped}")
    print(f"Output directory: {RAW_KEYPOINT_DIR}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
