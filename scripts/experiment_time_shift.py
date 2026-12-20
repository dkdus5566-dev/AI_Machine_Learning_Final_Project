"""벤데타 시간 방향 데이터 증강 실험 (학습 및 검증 전용).

기존 final_project/scripts 폴더에 이 파일을 저장한다.
final_project에서 실행할 명령
    python scripts/experiment_time_shift.py

original은 기존 CNN 가중치를 읽어서 검증만 한다.
control과 shift는 같은 초기값과 배치 순서로 학습한다.
새 결과는 results/experiments/temporal_shift/shift_실행시각 아래에 저장한다.
"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiment_compare_mlp_cnn import (
    SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE, NAMES, TemporalCNN,
    load_data, evaluate, save_csv,
)
from experiment_phase_sensitivity import mask_trajectory, CONDITIONS

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
ORIGINAL = ROOT / "results/experiments/mlp_vs_cnn/cnn_1d_best.pth"
TRAIN_RUNS = ROOT / "results/experiments/temporal_shift"
KST = timezone(timedelta(hours=9))
DATA = ROOT / "data/dataset"
OFFSETS = (-2, 0, 2)
CHECKS = ("shift_minus2", "shift_plus2", "shift_minus1", "shift_plus1")
TIMES = dict(zip(CHECKS, [-2, 2, -1, 1]))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, platform=platform.platform(), device="cpu",
                threads=torch.get_num_threads(), labels=dict(zip(NAMES, range(4))))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def load_cnn(path):
    model = TemporalCNN().cpu()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def shift_batch(x, shifts):
    """양수는 동작을 늦춘다. 모든 관절을 함께 옮기고 빈 부분은 끝 자세로 채운다."""
    times = np.arange(x.shape[1])[None, :] - np.asarray(shifts)[:, None]
    indices = np.clip(times, 0, x.shape[1] - 1)
    return x[np.arange(len(x))[:, None], indices, :]


def balanced_shifts(n):
    """각 영상에 3 epoch마다 -2, 0, +2를 순서만 섞어 한 번씩 적용한다."""
    rng = np.random.default_rng(SEED)
    schedule = np.zeros((EPOCHS, n), dtype=np.int64)
    for start in range(0, EPOCHS, 3):
        for clip in range(n):
            schedule[start:start+3, clip] = rng.permutation(OFFSETS)
    return schedule


def checked_data():
    if (SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE) != (42, 30, 16, 0.001):
        raise ValueError("Check the original comparison settings.")
    rows = read_rows(DATA / "dataset_metadata.csv")
    if len(rows) != 32:
        raise ValueError("Expected 32 metadata rows.")
    xt, yt, xv, yv, names = load_data()
    for split, count, y in (("train", 6, yt), ("val", 2, yv)):
        actual = [r['filename'] for r in rows if r['split'] == split]
        expected = [f"{a}_{split}_{i:02d}.npz" for a in NAMES for i in range(1, count+1)]
        raw = np.load(DATA / ("y_" + split + ".npy"), allow_pickle=False)
        if (actual != expected or not np.array_equal(y, np.arange(4).repeat(count))
                or not np.array_equal(y, raw)):
            raise ValueError(f"{split} metadata, label or order mismatch")
    if any(a.tobytes() == b.tobytes() for a in xt for b in xv):
        raise ValueError("Identical train and validation input found.")
    return xt, yt, xv, yv, [r['filename'] for r in rows if r['split'] == "train"], names


def state_digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(out, tag, xt, yt, xv, yv, train_names, schedule):
    torch.manual_seed(SEED)
    model = TemporalCNN().cpu()
    initial = state_digest(model)
    if sum(p.numel() for p in model.parameters()) != 89540:
        raise ValueError("Unexpected architecture")
    loader = DataLoader(TensorDataset(torch.arange(len(xt))), batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.CrossEntropyLoss()
    history, trace, order = [], [], []
    checkpoint = out / (tag + "_best.pth")
    best_key, best_epoch, best_state = (-1., -np.inf), 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch, (idx,) in enumerate(loader, 1):
            ids = idx.numpy()
            shifts = schedule[epoch-1, ids]
            xb = torch.from_numpy(shift_batch(xt[ids], shifts))
            yb = torch.from_numpy(yt[ids])
            order.append(tuple(ids.tolist()))
            for sample, d in zip(ids, shifts):
                trace.append(dict(model=tag, epoch=epoch, batch=batch,
                                  filename=train_names[sample], shift=int(d)))
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        ta, tl, _, _ = evaluate(model, xt, yt)
        va, vl, _, _ = evaluate(model, xv, yv)
        if not (np.isfinite(vl) and np.isfinite(tl)):
            raise ValueError("Non-finite loss")
        history.append(dict(model=tag, epoch=epoch, train_acc=ta, train_loss=tl,
                            val_acc=va, val_loss=vl))
        # 원본 검증 정확도가 같으면 검증 손실이 낮은 시점을 선택한다.
        if (va, -vl) > best_key:
            best_key, best_epoch = (va, -vl), epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"{tag:8s} {epoch:02d}/{EPOCHS} train={ta:.3f} loss={tl:.6f} "
              f"val={va:.3f} loss={vl:.6f}")
    torch.save(best_state, checkpoint)
    return dict(initial=initial, order=order, history=history, trace=trace,
                path=checkpoint, epoch=best_epoch)


def validate(tag, model, xv, yv, names):
    summaries, predictions = [], []
    for condition in ("full", *CHECKS, *CONDITIONS[1:]):
        if condition in TIMES:
            xx = shift_batch(xv, np.full(len(xv), TIMES[condition]))
        else:
            xx = mask_trajectory(xv, condition)
        acc, loss, probs, guesses = evaluate(model, xx, yv)
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        mask = yv == 1
        b_to_c = int((mask & (guesses == 2)).sum())
        c_to_b = int(((yv == 2) & (guesses == 1)).sum())
        b_margin = float((probs[mask, 1] - probs[mask, 2]).mean())
        summary = dict(model=tag, condition=condition, correct=int((guesses == yv).sum()),
                       n=len(yv), accuracy=acc, loss=loss, B_correct=int((mask & (guesses == 1)).sum()),
                       B_n=int(mask.sum()), B_to_C=b_to_c, C_to_B=c_to_b, mean_B_minus_C_on_B=b_margin)
        summaries.append(summary)
        print(f"{tag:8s} {condition:13s} {summary['correct']}/8 loss={loss:.6f} "
              f"B={summary['B_correct']}/2 B->C={b_to_c} C->B={c_to_b}")
        for i, filename in enumerate(names):
            predictions.append(dict(model=tag, condition=condition, filename=filename,
                                    actual=NAMES[yv[i]], predicted=NAMES[guesses[i]],
                                    correct=int(yv[i] == guesses[i]),
                                    **{"prob_"+c: float(probs[i,j]) for j,c in enumerate(NAMES)}))
    return summaries, predictions


def main(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    xt, yt, xv, yv, train_names, val_names = checked_data()
    original = ORIGINAL
    if not original.is_file():
        raise FileNotFoundError(f"Missing original CNN checkpoint: {original}")
    input_files = [DATA / f for f in ("X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy",
                                      "dataset_metadata.csv")] + [original]
    source_files = [SCRIPTS / f for f in ("experiment_compare_mlp_cnn.py",
                                           "experiment_phase_sensitivity.py", "p3_train_mlp.py")]
    source_files.append(Path(__file__).resolve())
    def fingerprints():
        return {path.relative_to(ROOT).as_posix(): digest(path) for path in input_files + source_files}
    before = fingerprints()
    plan = dict(**config(), seed=SEED, epochs=EPOCHS, batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE, optimizer="Adam", loss="CrossEntropyLoss",
                selected_by="max original validation accuracy, then min original validation loss",
                model="TemporalCNN", parameters=89540, train_shape=xt.shape, val_shape=xv.shape,
                shift_train_only="one shuffled permutation of -2,0,+2 per training clip per 3 epochs",
                padding="edge replication, no circular wrap, positive = delay",
                reference="original frozen CNN", control="matched retraining without augmentation",
                checks="Original val, paired shifts +/-2, exploratory +/-1, previous masks",
                caution="Same 8 videos, dependent transformations. No independent test used.",
                test_used=False, file_sha256=before)
    write_json(out / "settings.json", plan)
    print("Validation experiment only. Train:", xt.shape, "Val:", xv.shape)
    print("Environment:", config())
    schedule = balanced_shifts(len(xt))
    if not all(np.all((schedule == d).sum(axis=0) == 10) for d in OFFSETS):
        raise ValueError("Unbalanced schedule")
    runs = {}
    for tag, shifts in (("control", np.zeros_like(schedule)), ("shift", schedule)):
        runs[tag] = fit(out, tag, xt, yt, xv, yv, train_names, shifts)
    a, b = runs["control"], runs["shift"]
    if not (a["initial"] == b["initial"] and a["order"] == b["order"] and len(a["order"]) == 60):
        raise ValueError("Training arms are not paired")
    save_csv(out / "epoch_history.csv", a["history"] + b["history"])
    save_csv(out / "batch_trace.csv", a["trace"] + b["trace"])
    models = {"original": original, "control": a['path'], "shift": b['path']}
    summaries, predictions = [], []
    for tag, path in models.items():
        rows, per_clip = validate(tag, load_cnn(path), xv, yv, val_names)
        summaries.extend(rows)
        predictions.extend(per_clip)
    save_csv(out / "summary.csv", summaries)
    save_csv(out / "validation_predictions.csv", predictions)
    if before != fingerprints():
        raise RuntimeError("Input files changed during training")
    verified = dict(identical_initial_state_sha256=a["initial"], identical_batch_order=True,
                    steps_each=len(a["order"]), unchanged_inputs=True, exposures_per_clip_each=EPOCHS,
                    best_epoch={k: v["epoch"] for k, v in runs.items()},
                    checkpoint_sha256={k: digest(p) for k, p in models.items()})
    write_json(out / "verified.json", verified)
    print("Verified same initialization, batch order, 60 optimizer steps per arm, inputs unchanged.")
    print("Chosen epochs:", verified["best_epoch"])


class Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, message):
        self.log.write(message)
        self.log.flush()
        self.console.write(message)
        self.console.flush()
        return len(message)

    def flush(self):
        self.log.flush()
        self.console.flush()


def run():
    start = datetime.now(KST)
    out = TRAIN_RUNS / start.strftime("shift_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "terminal.log").open("x", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print("Started (KST):", start.isoformat())
            print("Python:", sys.executable)
            print("Script:", Path(__file__).resolve())
            print("Output:", out)
            try:
                main(out)
            except (Exception, KeyboardInterrupt):
                traceback.print_exc()
                print("Failed or interrupted (KST):", datetime.now(KST).isoformat())
                return 1
            print("Completed (KST):", datetime.now(KST).isoformat())
            print("Saved to:", out)
            return 0


if __name__ == "__main__":
    raise SystemExit(run())
