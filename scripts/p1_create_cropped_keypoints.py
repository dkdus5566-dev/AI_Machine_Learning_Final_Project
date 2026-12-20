"""Create final Expanded Left 2 train/val poses and frame-level quality reports."""

import csv
import hashlib
import math
import os
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import numpy as np

import check_pose_quality as quality
from experiment_crop_final_selection import region, torso_review
from experiment_crop_generalization import write_csv
from experiment_crop_pose import publish_result, reader, torso_tilt, writer
from p1_create_raw_keypoints import RAW_KEYPOINT_DIR, RAW_VIDEO_DIR, ROOT, extract_3d_keypoints


CROP_BOX = (400, 162, 1200, 958)
OUT = ROOT / "data" / "raw_keypoints_cropped"
REPORT = ROOT / "results" / "pose_quality"
SUMMARY = REPORT / "cropped_summary.csv"
SHEETS = REPORT / "cropped_contact_sheets"
EXPECTED = {f"{label}_{split}_{i:02d}" for label in "ABCD"
            for split, count in (("train", 6), ("val", 2)) for i in range(1, count + 1)}
# Extra inspection frames only; these have no effect on extraction.
REVIEW = {"A_train_01": [0, 25, 145, 153, 155], "A_val_01": [65, 70, 75],
          "A_val_02": [68, 72, 79], "B_train_01": [21, 31, 36, 39],
          "B_val_01": [0, 18, 28, 42], "C_train_02": [0, 12, 33, 66],
          "C_train_03": [0, 19, 34, 72], "C_train_04": [0, 18, 35, *range(59, 65)],
          "D_train_01": [16, 18, 24, 39, 46]}
LIMBS = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_npz(path, count):
    with np.load(path, allow_pickle=False) as archive:
        if archive.files != ["data"] or archive["data"].dtype.kind not in "fiu":
            raise ValueError(f"Expected one numeric data array in {path.name}")
    poses = quality.load_poses(path)  # Checks finite rows, integer frame IDs, 33 distinct joint IDs.
    if not poses or max(poses) >= count:
        raise ValueError(f"Empty archive or out-of-range frame IDs in {path.name}")
    return poses


def scan_video(source, cropped, row):
    """Check every decoded source frame. Verify the pixel stream passed to the extractor."""
    original_pixels = hashlib.sha256()
    with reader(source) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        row.update(fps=fps, total_frames=count, decoded_frames=0)
        if not np.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("Invalid video timing")
        blank = []
        sink = writer(cropped, "FFV1", fps, (800, 796)) if cropped else nullcontext()
        with sink as video:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                i = row["decoded_frames"]
                row["decoded_frames"] += 1
                if frame.shape != (1080, 1858, 3):
                    raise ValueError(f"Unexpected source dimensions {frame.shape} at {i}")
                patch = region(frame, CROP_BOX)
                if patch.shape != (796, 800, 3) or patch.dtype != np.uint8:
                    raise ValueError(f"Invalid crop at {i}")
                if np.all(patch == patch[0, 0]):
                    blank.append(i)
                if video is not None:
                    pixels = np.ascontiguousarray(patch)
                    original_pixels.update(pixels)
                    video.write(pixels)
    row["uniform_crop_ranges"] = quality.describe_gaps(blank)
    if row["decoded_frames"] != count:
        raise ValueError(f"Decoded {row['decoded_frames']} of {count} source frames")
    if cropped:
        decoded_pixels = hashlib.sha256()
        with reader(cropped) as cap:
            if cap.get(cv2.CAP_PROP_FRAME_COUNT) != count or not np.isclose(cap.get(cv2.CAP_PROP_FPS), fps):
                raise ValueError("Lossless crop timing mismatch")
            for i in range(count):
                ok, patch = cap.read()
                if not ok:
                    raise ValueError(f"Unreadable lossless crop at {i}")
                decoded_pixels.update(patch)
            if cap.read()[0] or decoded_pixels.digest() != original_pixels.digest():
                raise ValueError("Lossless crop frame order/pixels differ from the source")


def summarize(row, poses, raw):
    count, fps = row["total_frames"], row["fps"]
    found, baseline = set(poses), set(raw)
    missing = sorted(set(range(count)) - found)
    gaps = [[v for _, v in run] for _, run in
            groupby(enumerate(missing), key=lambda pair: pair[1] - pair[0])]
    long_gaps = [v for run in gaps if len(run) >= math.ceil(0.2 * fps) for v in run]
    # Compare only consecutive source frames. High speed is a review flag, not a correction.
    jumps = []
    peak, peak_frame, peak_joint = 0.0, None, None
    for i in sorted(found):
        if i - 1 not in found:
            continue
        speeds = fps * np.linalg.norm(poses[i][LIMBS, :3] - poses[i-1][LIMBS, :3], axis=1)
        idx = int(np.argmax(speeds))
        if speeds[idx] >= 12:
            jumps.append(i)
        if speeds[idx] > peak:
            peak, peak_frame, peak_joint = float(speeds[idx]), i, int(LIMBS[idx])
    row.update(raw_detected=len(raw), raw_pct=100*len(raw)/count, detected=len(poses),
               cropped_pct=100*len(poses)/count, missing_frames=" ".join(map(str, missing)),
               max_gap=max(map(len, gaps), default=0), long_gaps_ge_200ms=quality.describe_gaps(long_gaps),
               recovered=len(found-baseline), newly_missing=len(baseline-found),
               newly_missing_ranges=quality.describe_gaps(sorted(baseline-found)),
               jump_end_frames_ge_12m_s=quality.describe_gaps(jumps), peak_speed_m_s=round(peak, 2),
               peak_end_frame=peak_frame, peak_landmark=peak_joint, shoulders_below_hips=torso_review(poses))
    for label, group in (("raw", raw), ("crop", poses)):
        angles = [torso_tilt(group[i]) for i in range(19) if i in group]
        valid = [v for v in angles if v is not None]
        row[f"{label}_early_tilt_deg"] = round(float(np.median(valid)), 1) if valid else ""
    samples = set(np.linspace(0, count - 1, 4, dtype=int)) | set(REVIEW.get(Path(row["file"]).stem, []))
    if peak_frame is not None:
        samples.update((peak_frame - 1, peak_frame))
    if gaps:
        samples.add(max(gaps, key=len)[0])
    return sorted(i for i in samples if 0 <= i < count)


def contact_sheet(source, target, samples, raw, poses):
    extent = max(np.abs(p[:, :3] @ quality.VIEW.T).max() for g in (raw, poses) for p in g.values())
    scale = 190 / max(1.0, extent)
    tiles = []
    with reader(source) as cap:
        for i in samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i + 1:
                raise ValueError(f"Contact sheet seek failed at {i}")
            patch = region(frame, CROP_BOX).copy()
            x, y, r, b = CROP_BOX
            cv2.rectangle(frame, (x,y), (r-1,b-1), (225,75,245), 4)
            panels = [cv2.resize(frame, (344,200), interpolation=cv2.INTER_AREA),
                      cv2.resize(patch, (202,200), interpolation=cv2.INTER_AREA)]
            for group in (raw, poses):
                canvas = quality.render_frame(patch, "", i, group.get(i), scale)
                panels.append(cv2.resize(canvas[quality.TOP:,quality.VIDEO_WIDTH:], (196,200),
                                         interpolation=cv2.INTER_AREA))
            header = np.full((26, 938, 3), 32, np.uint8)
            for x, title in [(4,f"{source.stem}  #{i}"), (348,"Expanded Left 2"),
                             (550,"Raw skeleton"), (746,"Crop skeleton")]:
                quality.label(header,title,(x,19),0.48)
            tiles.append(np.vstack((header, np.hstack(panels))))
    if not cv2.imwrite(str(target), np.vstack(tiles)):
        raise OSError(f"Cannot write {target}")


def publish_new(source, dest):
    # An atomic hard link refuses an existing destination, including a concurrent writer's.
    output = NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".tmp")
    pending = Path(output.name)
    try:
        with output, source.open("rb") as stream:
            copyfileobj(stream, output)
        os.link(pending, dest)
    finally:
        pending.unlink(missing_ok=True)


def process(source, row, previous):
    clip = source.stem
    if clip not in EXPECTED:
        raise ValueError("Unexpected train/val filename")
    row["class"], row["split"], _ = clip.split("_")
    result = OUT / f"{clip}.npz"
    with TemporaryDirectory(dir=REPORT) as tmp:
        stage = Path(tmp)
        exists = result.exists()
        cropped = None if exists else stage / f"{clip}.mkv"
        scan_video(source, cropped, row)
        raw = validate_npz(RAW_KEYPOINT_DIR / result.name, row["total_frames"])
        row["source_sha256"] = digest(source)
        npz = result if exists else stage / result.name
        if not exists and not extract_3d_keypoints(cropped, stage, clip):
            raise ValueError("No poses detected")
        poses = validate_npz(npz, row["total_frames"])
        row["npz_sha256"] = digest(npz)
        if exists and previous:
            for field in ("source_sha256", "npz_sha256"):
                if previous.get(field) and previous[field] != row[field]:
                    raise ValueError(f"Previously recorded {field} differs; retained existing file")
        samples = summarize(row, poses, raw)
        sheet = stage / f"{clip}.jpg"
        contact_sheet(source, sheet, samples, raw, poses)
        publish_result(sheet, SHEETS / sheet.name)
        if not exists:
            publish_new(npz, result)
        row["status"] = "skipped" if exists else "success"


def save_table(path, rows):
    columns = dict.fromkeys(k for r in rows for k in r)
    with TemporaryDirectory(dir=REPORT) as tmp:
        staged = Path(tmp) / path.name
        write_csv(staged, [{k: r.get(k, "") for k in columns} for r in rows])
        publish_result(staged, path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    previous = {}
    if SUMMARY.is_file():
        with SUMMARY.open(encoding="utf-8-sig", newline="") as stream:
            previous = {r["file"]: r for r in csv.DictReader(stream)}
    sources = sorted(p for p in RAW_VIDEO_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    rows = []
    for source in sources:
        row = dict(file=source.name, status="failed", error="")
        try:
            process(source, row, previous.get(source.name))
        except Exception as exc:
            row["error"] = str(exc)
            # Keep the last known hashes if a corrupt file is encountered again.
            for field in ("source_sha256", "npz_sha256"):
                if previous.get(source.name, {}).get(field):
                    row[field] = previous[source.name][field]
        rows.append(row)
        print(f"{source.name}: {row['status']} {row['error']}", flush=True)
    for clip in sorted(EXPECTED - {p.stem for p in sources}):
        rows.append(dict(file=f"{clip}.mp4", status="failed", error="Expected video is missing"))
    save_table(SUMMARY, rows)
    classes = []
    for label in "ABCD":
        group = [r for r in rows if r.get("class")==label and r["status"] != "failed"]
        if group:
            worst = min(group, key=lambda r: r["cropped_pct"])
            classes.append(dict(label=label, videos=len(group), raw_mean_pct=np.mean([r["raw_pct"] for r in group]),
                                cropped_mean_pct=np.mean([r["cropped_pct"] for r in group]),
                                lowest_file=worst["file"], lowest_pct=worst["cropped_pct"]))
            print(classes[-1])
    if classes:
        save_table(REPORT / "cropped_class_summary.csv", classes)
    extras = {p.stem for p in OUT.glob("*.npz")} - EXPECTED
    if extras:
        print(f"Unexpected output NPZ files retained: {sorted(extras)}")
    print({s: sum(r["status"] == s for r in rows) for s in ("success","skipped","failed")})
    return int(bool(extras) or any(r["status"] == "failed" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
