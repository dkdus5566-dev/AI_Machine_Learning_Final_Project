"""벤데타 2차 독립 평가. final_project/scripts/에 저장하고 ai_ml에서 실행.
주 모델은 사용자가 사전 선정한 Windows 증강 CNN이다. 학습과 테스트 증강은 없다.
입력은 A_test2_01.mp4 ~ D_test2_02.mp4 총 8편이다.
기존 영상과 실험 폴더를 보존하고 새 실행 폴더에만 결과를 기록한다.
"""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import sys
import subprocess
import json
import zipfile

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "final_test2"
KST = timezone(timedelta(hours=9))


def launch():
    # 모델과 영상 라이브러리를 불러오는 단계부터 표준 출력과 오류를 한 파일에 기록한다.
    stamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S_%f")
    out = BASE / ("test2_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    print("Output:", out, flush=True)
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", out.name]
    with (out / "terminal.log").open("x", encoding="utf-8") as log:
        log.write("KST " + stamp + "\n" + json.dumps(cmd, ensure_ascii=False) + "\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", env=env) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8"))
                sys.stdout.flush()
            code = proc.wait()
        log.write("exit_code=" + str(code) + "\n")
    status = dict(success=code == 0, exit_code=code, ended_kst=datetime.now(KST).isoformat())
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            if file.suffix in (".log", ".csv", ".json"):
                z.write(file, file.name)
    print("SUCCESS" if code == 0 else "FAILED - see terminal.log")
    print("Results ZIP:", archive)
    return code


if __name__ == "__main__" and sys.argv[1:2] != ["--worker"]:
    raise SystemExit(launch())


import csv
import hashlib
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


import mediapipe as mp
import platform

CLASS_NAMES = ("A", "B", "C", "D")
LABELS = {name: i for i, name in enumerate(CLASS_NAMES)}
EXPECTED_CROP = (400, 162, 1200, 958)
EXPECTED_SOURCE_SIZE = (1858, 1080)
FINAL_MODEL_NAME = "cnn_shift"
EXPERIMENTS = ROOT / "results" / "experiments"
SHIFT_RUN = EXPERIMENTS / "temporal_shift" / "shift_20261219_141456_910100"
WEIGHTS = {
    "mlp": EXPERIMENTS / "mlp_vs_cnn" / "mlp_best.pth",
    "cnn_1d": EXPERIMENTS / "mlp_vs_cnn" / "cnn_1d_best.pth",
    "cnn_shift": SHIFT_RUN / "shift_best.pth",
}
EXPECTED_HASH = {
    "mlp": "de731f35580bed89282f8fc6649896305e666a3522361f8a7ecf067b99928f98",
    "cnn_1d": "df0e6a7edc32c1e8365adcd7c3c16e63e54d1367753c0f19c6b81446bae63cab",
    "cnn_shift": "41fdbc57f539a5f36be3d4ef741823ddaf68d82d73fc72f588726d4bb37fdfa9",
}
# 기존 32개 영상과 1차 독립 평가 8개 영상의 저장된 파일 해시
PRIOR = {
    "A_train_01.mp4": "d9b97e7a262d27bbafdce017111aebab17d9d0a7846d592a6503825f29dcb397",
    "A_train_02.mp4": "333b35e7d117c6e9f325b8d2dd3cd0437da3e33196ee6e507693e78dfa26c731",
    "A_train_03.mp4": "06abc66273168da4f24905944bd999e8c9216f0f1641634edc2186275984347e",
    "A_train_04.mp4": "7a38a83fcf4ecd747a10729c78c65d17ccac0b5aa57772db263c85b929ae7ad2",
    "A_train_05.mp4": "2b1e450c9355222c2ce8b6e82adfffb87315d87bcb2f198ea7d1dd252b5a9fc6",
    "A_train_06.mp4": "e04c3fefc88036af945e3e62ff351a2a00362bf5fd6ba60b0e547eb380c532b0",
    "A_val_01.mp4": "a97a2c769260e603959b40a39b30a04873110a33fd703843ee4c5166a291bb26",
    "A_val_02.mp4": "56c14595d316f536366fb6103ca559ddc2644c6ae0d17709d1063e7afde287a1",
    "B_train_01.mp4": "f7b28cd33c07fd3b6916cfeeb93dceb81fa987b80267e281f284d48b4a499ba4",
    "B_train_02.mp4": "3b361834eb5abfbfd4ad115e5e9b83a64ed581a535d48fa70835bcb89bd710b4",
    "B_train_03.mp4": "3da9f0b46d02532087503569924eb8060e4d616bb40e27217e75705f29ef4add",
    "B_train_04.mp4": "a537daefa5054e1b9cac79d807ad7b118d6498223d8304290dabc9e963627811",
    "B_train_05.mp4": "d25f599ba39eca44be932c33244dc7e5b39c313c6df59e8b4a7a9ede2075ec73",
    "B_train_06.mp4": "96cb3436bedea3356c7c70898f9e9d98d2d60cb0e5ac692e07e9cc8663b1ae75",
    "B_val_01.mp4": "474590dccac29009334a409369e06015525920b7214581ace104730b90f0afd1",
    "B_val_02.mp4": "b1d95e177968c7a03b74b99b3c68dbe9032a10ec26cc6cc4f120a168965ad6b2",
    "C_train_01.mp4": "383b689aade130baa4e16af4ca4a2f3ec30d7a77f2b3d2165ae5ed3c063b378f",
    "C_train_02.mp4": "aa78727c256fe5e691c56a901232a4309878c84546a6bb72f9364b2362a3ad05",
    "C_train_03.mp4": "cc618a4ac3eb1e66af53e8a81dda5442e40198944330ec089075651fda66c6d3",
    "C_train_04.mp4": "7af3f2275e4fa3e7de2428110bf09b2e897f3c61b54549f32aadb6ca23645882",
    "C_train_05.mp4": "636577e6d5c83ea5ec1cd6313d9e8f368e4f980d53cd5be6ea87bb68ae411a0a",
    "C_train_06.mp4": "7364a37baf8d390158c5cfaa7b63797d867dc0f5f0472b136db431f807fc3033",
    "C_val_01.mp4": "780812849d892f4429fbff8646e89db48793b5a8a6adb44e5e428764d787ad51",
    "C_val_02.mp4": "73bf6761642cdf96d5e8c66405d92dfee31db761fb9367dd64134689f8ecf4b7",
    "D_train_01.mp4": "da52cbdc735b34e5184a1369aa29c0c1864edc93fddf154db5e7c350033dcad2",
    "D_train_02.mp4": "8ee1936afdabe43b8c10a22e0dde7d731d7d2a28e99d33bb17d36f01fd3b46f9",
    "D_train_03.mp4": "34ba7e289a957f4c5e73af13bf41f8f9a8af1f1b0b68ad305f94be8e32577f9c",
    "D_train_04.mp4": "150caf974737c1c4d983aae05be63a8ee18bcadaa325e7afe2a3489d68cb169f",
    "D_train_05.mp4": "c3602d426885ee6ee74de29228100ecc6a8ca8a7dc4089ff31f0a062dc9dde2b",
    "D_train_06.mp4": "d7960f965866670e6a033ce99b42c8139cbb3e28aa7b9b062f750f4f1cf95b1a",
    "D_val_01.mp4": "444bfdc710441d75c63ec306899a238fcfd1befc81b5d2996ab6d4893679e724",
    "D_val_02.mp4": "7865d1fce76fd173b1465792ac0a7a1dfdad34e60b39c9eaf815aa8a323c0716",
    "A_test_01.mp4": "e4106127a8a3d3c20833c62d4d45dc6d8c96328bd9b7ac70e01535b93517fe1c",
    "A_test_02.mp4": "24f4c30865d8e3f28033b51ce96a5c1215685232ec223dafd0a00f1573cd9872",
    "B_test_01.mp4": "224181298329c48e08d15c7911e5f6290083b1613f506ed45a5bc1e5b44b7d06",
    "B_test_02.mp4": "7aa8e9579f3dd3df471f7032402e44a99cbd7630f4f554539a4e2d779af88b1a",
    "C_test_01.mp4": "39e3c88a80f6ed7c29dd0cbc44e2c9f5a2a5416638e1c1f37c289e73468d2a94",
    "C_test_02.mp4": "600ac7ebba81e9a94c845d2c50143ebb280b27428e19c9997e93503d6a1e4827",
    "D_test_01.mp4": "6fbddd750c1d0d71c424ec0ede85f067cbe30951d3cc66385a7941ff668c2c25",
    "D_test_02.mp4": "dfd56ae29c830c698b67e1beee71954baecb2c38148bb360158a2bf5f88bb982"
}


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
        npz_dest.parent.mkdir(parents=True, exist_ok=True)
        if npz_dest.exists():
            raise FileExistsError(
                f"Existing test NPZ: {npz_dest}. Remove only after verifying provenance; "
                "do not silently overwrite it."
            )
        npz_dest.write_bytes(extracted.read_bytes())
        return fps, frame_count


def load_test_sequence(video_path: Path, keypoints: Path) -> tuple[np.ndarray, dict]:
    npz_path = keypoints / f"{video_path.stem}.npz"
    fps, total_frames = crop_and_extract(video_path, npz_path)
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



def find_new_videos():
    expected = [f"{c}_test2_{i:02d}" for c in CLASS_NAMES for i in (1, 2)]
    folders = [ROOT / "data" / name for name in ("test2_videos", "test_videos")]
    groups = []
    for folder in folders:
        matches = [p for p in folder.glob("*") if p.is_file() and
                   p.suffix.lower() == ".mp4" and "_test2_" in p.stem.lower()]
        if matches:
            groups.append(sorted(matches))
    if len(groups) != 1 or [p.stem for p in groups[0]] != expected:
        raise ValueError("Put exactly A_test2_01.mp4 through D_test2_02.mp4 "
                         "together in data/test2_videos or data/test_videos. "
                         f"Found: {[[p.name for p in g] for g in groups]}")
    return groups[0]


def main(out):
    if out.resolve().parent != BASE.resolve() or not out.is_dir() or any(
            p.name != "terminal.log" for p in out.iterdir()):
        raise ValueError("Use a fresh output directory via the normal launch command.")
    if tuple(CROP_BOX) != EXPECTED_CROP:
        raise ValueError(f"Crop changed: {CROP_BOX}")
    print("Preselected model:", FINAL_MODEL_NAME, "Crop:", CROP_BOX)
    paths = find_new_videos()
    hashes = {name: sha256(p) for name, p in WEIGHTS.items()}
    for name, value in hashes.items():
        if value != EXPECTED_HASH[name]:
            raise ValueError(f"Unexpected weights: {WEIGHTS[name]}. Check original files.")
    sources = {p.name: sha256(p) for p in paths}
    if len(set(sources.values())) != 8 or set(sources.values()).intersection(PRIOR.values()):
        raise ValueError("Exact duplicate of a prior video or duplicate within Test 2.")
    for status in BASE.glob("test2_*/status.json"):
        if json.loads(status.read_text(encoding="utf-8"))["success"]:
            old = json.loads((status.parent / "evaluation_protocol.json").read_text(encoding="utf-8"))
            if set(old["test_video_hashes"].values()).intersection(sources.values()):
                raise ValueError(f"Already evaluated. See {status.parent}")
    protocol = dict(final_model_selected_before_test=FINAL_MODEL_NAME,
                    time_kst=datetime.now(KST).isoformat(), training_run=SHIFT_RUN.name,
                    checkpoint_sha256=hashes, checkpoints={k:str(v.relative_to(ROOT)) for k,v in WEIGHTS.items()},
                    test_video_hashes=sources, folder=str(paths[0].parent.relative_to(ROOT)),
                    crop_box=CROP_BOX, input_shape=[30,99], labels=LABELS, source_size=EXPECTED_SOURCE_SIZE,
                    python=platform.python_version(), torch=str(torch.__version__), opencv=cv2.__version__,
                    numpy=np.__version__, mediapipe=mp.__version__, training=False,
                    test_augmentation=False, script_sha256=sha256(Path(__file__)),
                    note="Byte duplicates checked against 40 prior files. Recording independence requires session notes.")
    (out / "evaluation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    torch.set_num_threads(1)
    models = {k:load_frozen_model(k, v) for k,v in WEIGHTS.items()}
    seqs, quality = [], []
    for i, path in enumerate(paths, 1):
        print(f"[{i}/8] {path.name}", flush=True)
        sequence, row = load_test_sequence(path, out / "keypoints")
        if sources[path.name] != row["source_sha256"]:
            raise ValueError("Input changed during extraction")
        seqs.append(sequence)
        quality.append(row)
        print("Detected:", row["detected_frames"], "/", row["total_frames"])
    save_csv(out / "pose_quality.csv", quality)
    names = [p.name for p in paths]
    xx = np.stack(seqs).astype(np.float32)
    yy = np.array([LABELS[p.stem[0]] for p in paths], dtype=np.int64)
    if xx.shape != (8,30,99) or not np.array_equal(yy, np.arange(4).repeat(2)):
        raise ValueError("Invalid test inputs")
    np.save(out / "X_test2.npy", xx)
    np.save(out / "y_test2.npy", yy)
    summaries, predictions = [], []
    for name, model in models.items():
        result, rows, cm = evaluate(name, model, xx, yy, names)
        if not np.isfinite(result["test_loss"]):
            raise ValueError("Nonfinite loss")
        result.update(B_correct_2=int(cm[1,1]), B_to_C=int(cm[1,2]), C_to_B=int(cm[2,1]))
        summaries.append(result)
        predictions.extend(rows)
        save_csv(out / f"{name}_confusion_matrix.csv",
                 [{"actual/predicted": c, **dict(zip(CLASS_NAMES, map(int, values)))}
                  for c, values in zip(CLASS_NAMES, cm)])
    save_csv(out / "test_predictions.csv", predictions)
    save_csv(out / "summary.csv", summaries)
    if hashes != {k:sha256(v) for k,v in WEIGHTS.items()}:
        raise RuntimeError("Checkpoint changed during evaluation")
    for row in summaries:
        print(f"{row['model']}: {row['n_correct']}/8 loss={row['test_loss']:.6f} "
              f"B={row['B_correct_2']}/2 B->C={row['B_to_C']} C->B={row['C_to_B']}")
    print("Completed. No training or test-time augmentation.")


if __name__ == "__main__":
    main(BASE / sys.argv[2])
