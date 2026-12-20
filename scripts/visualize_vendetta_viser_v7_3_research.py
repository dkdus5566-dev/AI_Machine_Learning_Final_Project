"""VENDETTA Viser v7.3 — research-purpose tabs, legible model evidence, cached playback.

Put in final_project/scripts. 2차 테스트 and 증강 CNN use saved results only. Run with the same Python that can import viser.
NO retraining, no re-extraction, no changes to checkpoints or test results.

Uses exact time grid of p2_create_dataset.py: target frames 0..(total_frames-1).
The matching original-video frame is the nearest frame on this grid.
If the pose for this source frame was undetected, the shown 3D pose is linearly
interpolated from the nearest available detected frames, like model input.
Only the visual 3D layout offsets/scaling differ from input coordinates.
"""
from __future__ import annotations

import argparse
import csv
import time
import webbrowser
from collections import OrderedDict
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "visualization" / "viser_v7"
CROP = (400, 162, 1200, 958)
N_STEPS = 30
# Render-only caches; neither video/keypoint/model files are changed.
# Keep up to 128 RGB panels (~106 MB); compressed video frames use little RAM.
MAX_PANEL_CACHE = 128
PANEL_CACHE: OrderedDict[tuple[str, str, int], np.ndarray] = OrderedDict()

LABELS = {
    "A": "기본 공격",
    "B": "소용돌이 질주",
    "C": "치솟는 베기",
    "D": "칼날 투영",
}

PALETTE = {
    "A": (50, 170, 114),
    "B": (53, 136, 235),
    "C": (229, 147, 62),
    "D": (163, 102, 226),
}

BONES = np.asarray([
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
], dtype=np.int64)


DATA = ROOT / "data"
RESULTS = ROOT / "results"
TEST1 = RESULTS / "final_test"
TEST2 = RESULTS / "final_test2" / "test2_20261220_061714_523266"
SHIFT = RESULTS / "experiments" / "temporal_shift" / "shift_20261219_141456_910100"
MODELS = {"mlp": "MLP", "cnn_1d": "1D CNN", "cnn_shift": "증강 CNN"}
SPLITS = {"검증": "val", "1차 테스트": "test", "2차 테스트": "test2"}


def find_video_npz(stem):
    split = stem.split("_")[1]
    videos, keys, meta = {
        "val": ("raw_videos", DATA / "raw_keypoints_cropped", DATA / "dataset/dataset_metadata.csv"),
        "test": ("test_videos", DATA / "test_keypoints_cropped", TEST1 / "pose_quality.csv"),
        "test2": ("test2_videos", TEST2 / "keypoints", TEST2 / "pose_quality.csv"),
    }[split]
    return DATA / videos / (stem + ".mp4"), keys / (stem + ".npz"), meta


def timeline(stem, video, meta):
    if meta.is_file():
        with meta.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if Path(row["filename"]).stem == stem:
                    fps, n = float(row["fps"]), int(row["total_frames"])
                    if fps > 0 and n > 1:
                        return fps, n
    if video.is_file():
        return video_meta(video)
    raise FileNotFoundError(f"Need timing for {stem} in {meta}")


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as file:
        data = np.asarray(file["data"], dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
        raise ValueError(f"Invalid NPZ (expected N x 6): {path}: {data.shape}")
    order = np.lexsort((data[:, 1], data[:, 0]))
    data = data[order]
    frames = data[:, 0].astype(np.int64)
    joints = data[:, 1].astype(np.int64)
    unique, counts = np.unique(frames, return_counts=True)
    if len(unique) < 2 or not np.all(counts == 33):
        raise ValueError(f"Incomplete landmark frames: {path}")
    grouped = data.reshape(len(unique), 33, 6)
    if not np.all(grouped[:, :, 1] == np.arange(33)):
        raise ValueError(f"Joint index mismatch: {path}")
    return unique, grouped[:, :, 2:5].astype(np.float32)


def video_meta(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0 or count < 2:
        raise ValueError(f"Invalid FPS or frame count: {path}")
    return fps, count


def build_exact_30(frame_ids: np.ndarray, motion: np.ndarray, nframes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact p2 input: np.linspace(0,(total_frames-1)/fps,30) + interp(frame/fps)."""
    if frame_ids.min() < 0 or frame_ids.max() >= nframes:
        raise ValueError("Landmark frame IDs outside source video range")
    target = np.linspace(0.0, nframes - 1.0, N_STEPS)
    flat = motion.reshape(len(frame_ids), 99)
    x = np.zeros((N_STEPS, 99), dtype=np.float32)
    for col in range(99):
        x[:, col] = np.interp(target, frame_ids, flat[:, col])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite normalized sequence")
    nearest = np.rint(target).astype(int)
    detected = np.isin(nearest, frame_ids)
    return x.reshape(N_STEPS, 33, 3), nearest, detected


def read_predictions() -> dict[str, dict[str, dict]]:
    result = {}
    paths = [
        ROOT / "results" / "experiments" / "mlp_vs_cnn" / "validation_predictions.csv",
        ROOT / "results" / "final_test" / "test_predictions.csv",
        TEST2 / "test_predictions.csv",
        SHIFT / "validation_predictions.csv",
    ]
    for path in paths:
        if not path.exists():
            print(f"NOTE: prediction CSV absent: {path}")
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                stem = Path(row.get("filename", "")).stem
                model = row.get("model", "")
                if path.parent == SHIFT:
                    if model != "shift" or row.get("condition") != "full":
                        continue
                    model = "cnn_shift"
                if not stem or model not in MODELS:
                    continue
                pred = row.get("predicted", "?")
                conf = row.get("confidence") or row.get(f"prob_{pred}") or row.get("pred_prob")
                try:
                    p = float(conf) if conf else None
                except ValueError:
                    p = None
                result.setdefault(stem, {})[model] = {
                    "actual": row.get("actual", "?"),
                    "predicted": pred,
                    "confidence": p,
                    "probs": {
                        k: float(row[f"prob_{k}"])
                        for k in LABELS if row.get(f"prob_{k}")
                    },
                }
    return result


def get_clip(stem: str, predictions: dict) -> dict:
    video, npz, meta = find_video_npz(stem)
    fps, frames = timeline(stem, video, meta)
    frame_ids, motion = load_npz(npz)
    pose, src_indices, detected = build_exact_30(frame_ids, motion, frames)
    return {
        "stem": stem, "video": video, "npz": npz, "fps": fps,
        "frames": frames, "detected_frames": len(frame_ids),
        "pose": pose, "source_idx": src_indices, "source_detected": detected,
        "predictions": predictions.get(stem, {}),
    }


def draw_text(frame, text: str, xy: tuple[int, int], size=.54, color=(255, 255, 255)):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def preload_display_frames(clip: dict) -> None:
    """Decode required source frames ONCE, sequentially; cache resized JPEG panels.

    Old v5 issued a random seek/MP4 decode for every displayed step and every
    clip, which can stall both the pose and the synchronized video.
    This function is visualization-only and does not alter 30-step landmarks.
    """
    if "display_frames" in clip:
        return
    required = {int(i) for i in clip["source_idx"]}
    max_required = max(required)
    cap = cv2.VideoCapture(str(clip["video"]))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {clip['video']}")

    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    x1, y1, x2, y2 = CROP
    start = time.perf_counter()
    try:
        for frame_id in range(max_required + 1):
            ok = cap.grab()
            if not ok:
                raise RuntimeError(f"Cannot grab {clip['stem']} frame {frame_id}")
            if frame_id not in required:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Cannot decode {clip['stem']} frame {frame_id}")
            if frame.shape[0] < y2 or frame.shape[1] < x2:
                raise ValueError(f"Unexpected video size in {clip['stem']}: {frame.shape}")
            original = frame.copy()
            cv2.rectangle(original, (x1, y1), (x2 - 1, y2 - 1), (235, 0, 235), 4)
            original = cv2.resize(original, (530, 276), interpolation=cv2.INTER_AREA)
            cropped = cv2.resize(frame[y1:y2, x1:x2], (350, 276), interpolation=cv2.INTER_AREA)
            # JPEG-compressed RAM cache: lower memory than 30 full-resolution frames.
            ok_a, jpg_a = cv2.imencode(".jpg", original, [cv2.IMWRITE_JPEG_QUALITY, 85])
            ok_b, jpg_b = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok_a or not ok_b:
                raise RuntimeError(f"JPEG cache error: {clip['stem']} frame {frame_id}")
            result[frame_id] = (jpg_a, jpg_b)
    finally:
        cap.release()
    clip["display_frames"] = result
    print(f"Preloaded {clip['stem']}: {len(result)} unique video frames in "
          f"{time.perf_counter() - start:.2f}s (reused during playback)")


def image_for(clip: dict, step: int, model_view: str) -> np.ndarray:
    """Legible evidence card for one *whole video* prediction.

    Source frame and display text are for presentation only. No model inference.
    """
    key = (clip["stem"], model_view, step)
    if key in PANEL_CACHE:
        PANEL_CACHE.move_to_end(key)
        return PANEL_CACHE[key]

    preload_display_frames(clip)
    src_id = int(clip["source_idx"][step])
    jpg_a, jpg_b = clip["display_frames"][src_id]
    original = cv2.imdecode(jpg_a, cv2.IMREAD_COLOR)
    cropped = cv2.imdecode(jpg_b, cv2.IMREAD_COLOR)
    if original is None or cropped is None:
        raise RuntimeError(f"Failed cached JPEG decode for {clip['stem']}")

    result = card_template(clip, model_view).copy()
    result[86:362, 22:552] = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    result[86:362, 578:928] = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    if not clip["source_detected"][step]:
        result[86:94, 578:928] = (255, 175, 45)
    PANEL_CACHE[key] = result
    PANEL_CACHE.move_to_end(key)
    while len(PANEL_CACHE) > MAX_PANEL_CACHE:
        PANEL_CACHE.popitem(last=False)
    return result


def rotate_for_viser(rgb):
    # Front (+Z): retain vertical correction, remove the horizontal reflection.
    return np.ascontiguousarray(rgb[::-1, :, :])


def card_template(clip, overlay):
    templates = clip.setdefault("templates", {})
    if overlay in templates:
        return templates[overlay]
    cls = clip["stem"][0]
    panel = np.full((448, 960, 3), (20, 29, 43), dtype=np.uint8)
    try:
        import os
        from PIL import Image, ImageDraw, ImageFont
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        choices = [fonts / "malgunbd.ttf", fonts / "malgun.ttf",
                   Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                   Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")]
        font_path = next(f for f in choices if f.is_file())
        canvas = Image.fromarray(panel)
        draw = ImageDraw.Draw(canvas)

        def put(x, y, msg, size, width, color="white"):
            while True:
                font = ImageFont.truetype(str(font_path), size)
                box = draw.textbbox((0, 0), msg, font=font)
                if box[2] - box[0] <= width or size <= 16:
                    break
                size -= 2
            draw.text((x - box[0], y - box[1]), msg, font=font, fill=color)

        put(24, 17, f"{cls}  {LABELS[cls]}", 54, 560)
        put(610, 29, clip["stem"], 34, 320, "#a7c6e9")
        models = visible_models(clip, overlay)
        if not models:
            put(24, 384, "원본 · 추출 영역", 40, 530)
            put(582, 384, "자세 추출 입력", 40, 350)
        for i, m in enumerate(models):
            w = 924 // len(models)
            p = clip["predictions"].get(m)
            msg, color = MODELS[m] + " · 기록 없음", "#bdc9df"
            if p:
                label = p["predicted"]
                pct = f"{p['confidence']:.1%}" if p["confidence"] is not None else ""
                outcome = "정분류" if label == cls else "오분류"
                color = "#69e4ba" if label == cls else "#ff9186"
                msg = f"{MODELS[m]}  {label}  {pct}"
                if len(models) == 1:
                    msg += "  ·  " + outcome
            put(22 + i*w, 385, msg, 42 if len(models)==1 else 34, w-14, color)
        panel = np.asarray(canvas).copy()
    except (ImportError, StopIteration, OSError, AttributeError):
        print("Korean card font unavailable. Check Pillow and Malgun Gothic.")
        draw_text(panel, f"{cls}  {clip['stem']}", (25, 60), 1.6)
        for i, m in enumerate(visible_models(clip, overlay)):
            pred = clip["predictions"].get(m, {}).get("predicted", "?")
            draw_text(panel, f"{m} > {pred}", (22 + i*308, 420), 1.)
    templates[overlay] = panel
    return panel


def visible_models(clip, overlay):
    if overlay == "Motion":
        return []
    if overlay == "All":
        return list(MODELS)[:2 if "_test_" in clip["stem"] else 3]
    return ["cnn_shift"]


def evidence(clips, overlay, bars, colors):
    parts = []
    for i, clip in enumerate(clips):
        stem = clip["stem"]
        parts.append(f'<div style="margin-top:10px"><span style="color:rgb{colors[i]}">●</span> <b>{stem}</b> · 정답 {stem[0]}</div>')
        for model in visible_models(clip, overlay):
            p = clip["predictions"].get(model)
            name = MODELS[model]
            if not p:
                parts.append(f"<div>{name} · 기록 없음</div>")
                continue
            label = p["predicted"]
            ok = label == stem[0]
            color = "#18ab81" if ok else "#ee665a"
            pct = f"{p['confidence']:.2%}" if p["confidence"] is not None else "?"
            parts.append(f'<div style="margin:5px 0;border-left:4px solid {color};padding-left:6px">'
                         f'<b>{name} → {label}</b> · {pct} · {"정분류" if ok else "오분류"}</div>')
            if bars:
                for k, v in p["probs"].items():
                    shade = color if k == label else "#8997af"
                    parts.append(f'<div style="display:flex;align-items:center;gap:7px;font-size:12px">'
                                 f'{k}<div style="flex:1;background:#8492a533;border-radius:4px">'
                                 f'<div style="height:7px;background:{shade};width:{v:.5%};border-radius:4px"></div>'
                                 f'</div><span style="width:57px;text-align:right">{v:.2%}</span></div>')
    if any("_test_" in c["stem"] for c in clips):
        parts.append("<p>증강 CNN은 1차 테스트 이후에 개발하여 1차 테스트에서 평가하지 않았습니다.</p>")
    return "".join(parts)



CLIP_COLORS = [
    (57, 139, 241),   # blue / validation
    (247, 151, 70),   # orange / test_01
    (166, 89, 230),   # violet / test_02
    (44, 178, 146),   # teal
]


def view_clips(name):
    if name == "1차 테스트 · B 오분류":
        return ("B_val_01", "B_test_01", "B_test_02")
    _, dataset, action, take = name.split(" | ")
    return tuple(f"{k}_{SPLITS[dataset]}_{take}" for k in (LABELS if action == "전체" else [action]))


def pose_for_display(clip: dict, step: int, scale: float, mirror_x: bool,
                     ground_y: float) -> np.ndarray:
    """Pure DISPLAY transform. Raw 30x33x3 sequence is never modified."""
    raw = clip["pose"][step]
    center = 0.5 * (raw[23] + raw[24])
    p = (raw - center) * scale
    if mirror_x:
        p = p.copy()
        p[:, 0] = -p[:, 0]  # display-only horizontal mirror
    p[:, 1] -= ground_y  # stable ground reference per clip, not per-frame foot snapping
    return np.asarray(p, dtype=np.float32)


def ground_reference(clip: dict, scale: float) -> float:
    seq = clip["pose"]
    pelvis = 0.5 * (seq[:, 23] + seq[:, 24])
    local_feet_y = ((seq[:, (31, 32), 1] - pelvis[:, None, 1]) * scale).min(axis=1)
    # Stable display line at 5th percentile; not a measured game-world floor.
    return float(np.quantile(local_feet_y, 0.05))


def layout_spec(n: int, videos: bool, layout_value: str):
    """Return image and skeleton anchors in a shared 3D coordinate system."""
    use_columns = (layout_value == "가로" or
                   (layout_value == "자동" and n <= 4))
    layout = "columns" if use_columns else "rows"
    items = []
    for i in range(n):
        if use_columns:
            x = (i - (n - 1) / 2) * (3.4 if videos else 3.55)
            # Photo ABOVE the 3D skeleton when columns + video are used.
            sk = (x, -0.6 if videos else 0.0, 0.05)
            im = (x, 1.95, -0.15)
            ground = (x, -0.6 if videos else 0.0, 0.05)
        else:
            y = ((n - 1) * .5 - i) * 2.78
            # Photo LEFT, 3D pose RIGHT, as in working v4.
            sk = (2.5, y, 0.1)
            im = (-1.65, y, -0.10)
            ground = (2.5, y, 0.1)
        items.append({"sk": sk, "img": im, "ground": ground})
    return layout, items


def existing_viewer(port: int) -> bool:
    """Only reuse a responding listener launched from this copy of the V7 script."""
    try:
        import psutil
    except ImportError:
        return False
    script = Path(__file__).resolve()
    try:
        for conn in psutil.net_connections(kind="tcp4"):
            if (conn.status != psutil.CONN_LISTEN or not conn.pid
                    or conn.laddr != ("127.0.0.1", port)):
                continue
            proc = psutil.Process(conn.pid)
            for arg in proc.cmdline()[1:]:
                if Path(arg).name != script.name:
                    continue
                path = Path(arg)
                if not path.is_absolute():
                    path = Path(proc.cwd()) / path
                if path.resolve() == script:
                    http = HTTPConnection("127.0.0.1", port, timeout=1)
                    try:
                        http.request("GET", "/")
                        return http.getresponse().status == 200
                    finally:
                        http.close()
    except (psutil.Error, OSError, HTTPException):
        pass
    return False


def open_viewer(port: int):
    url = f"http://127.0.0.1:{port}/"
    print(f"Viser v7.3 research UI: {url}", flush=True)
    if not webbrowser.open(url):
        print(f"Open this address in your browser: {url}")


def run_viewer(port: int, fps: float, start_mode: str):
    try:
        import viser
    except ImportError as exc:
        raise SystemExit("Viser not installed in selected ai_ml Python environment") from exc

    if existing_viewer(port):
        open_viewer(port)
        return

    prediction_data = read_predictions()
    cache: dict[str, dict] = {}
    server = viser.ViserServer(host="127.0.0.1", port=port)
    if server.get_port() != port:
        print(f"Port {port} is busy. Starting this viewer on port {server.get_port()}.")
    server.scene.set_up_direction((0., 1., 0.))

    def apply_theme(dark: bool):
        try:
            server.gui.configure_theme(
                dark_mode=dark, control_width="medium"
            )
            if hasattr(server.gui, "main_panel"):
                server.gui.main_panel.dock_left()
        except Exception as e:
            print("Theme controls partially unavailable:", e)
        try:
            color = (17, 20, 26) if dark else (247, 248, 251)
            server.scene.set_background_image(np.full((16, 16, 3), color, dtype=np.uint8), format="png")
        except Exception as e:
            print("Viewport background theme unavailable:", e)

    apply_theme(True)
    gui = server.gui
    gui.add_markdown("## 벤데타 동작 분류")
    # PLAYBACK: stays visible when switching tabs.
    playing = gui.add_checkbox("재생", initial_value=False)
    step_slider = gui.add_slider("시간 단계 (0–29)", min=0, max=29, step=1, initial_value=0)
    speed = gui.add_dropdown("재생 속도", options=("0.5x", "1x", "1.5x", "2x"), initial_value="1x")
    with gui.add_folder("단계별 이동", expand_by_default=False):
        prev = gui.add_button("이전 단계")
        next_ = gui.add_button("다음 단계")
        status = gui.add_text("원본 프레임", initial_value="", disabled=True)

    # Keep the most important result visible without opening advanced settings.
    active_view = gui.add_markdown("")

    tabs = gui.add_tab_group()

    with tabs.add_tab("동작 비교"):
        gui.add_markdown("네 동작을 동시에 재생합니다. 개별 영상은 **모델 비교**에서 선택하세요.")
        group_split = gui.add_dropdown("데이터셋", options=tuple(SPLITS), initial_value="2차 테스트")
        group_take = gui.add_dropdown("영상 번호", options=("01", "02"), initial_value="01")
        group_btn = gui.add_button("네 동작 함께 보기")

    with tabs.add_tab("오분류"):
        b_error = gui.add_button("1차 테스트 · B → C 두 사례와 검증 영상")
        error_a = gui.add_button("2차 테스트 · MLP · A → B")
        error_b = gui.add_button("2차 테스트 · 1D CNN · B → C")

    with tabs.add_tab("모델 비교"):
        split = gui.add_dropdown("데이터셋", options=tuple(SPLITS), initial_value="2차 테스트")
        action = gui.add_dropdown("동작", options=tuple(f"{k} · {v}" for k, v in LABELS.items()), initial_value="B · 소용돌이 질주")
        take = gui.add_dropdown("영상 번호", options=("01", "02"), initial_value="01")
        only_final = gui.add_checkbox("최종 모델만 보기 · 증강 CNN", initial_value=False)
        compare = gui.add_button("예측 결과 보기")

        @split.on_update
        def _(_event):
            only_final.visible = split.value != "1차 테스트"

    with tabs.add_tab("설정"):
        gui.add_markdown("화면 표시만 바뀝니다. 영상 위 주황색 선은 해당 원본 프레임의 자세가 누락되었음을 뜻합니다.")
        show_video = gui.add_checkbox("원본과 크롭 영상 표시", initial_value=True)
        arrangement = gui.add_dropdown("화면 배치", options=("자동", "세로", "가로"), initial_value="자동")
        mirror_pose = gui.add_checkbox("관절 좌우 반전", initial_value=False)
        grid_toggle = gui.add_checkbox("바닥 격자 표시", initial_value=True)
        white_mode = gui.add_checkbox("밝은 화면", initial_value=False)
        with gui.add_folder("관절 색상", expand_by_default=False):
            color_controls = [gui.add_rgb(f"관절 {i+1}", initial_value=CLIP_COLORS[i]) for i in range(4)]
        with gui.add_folder("카메라 조작", expand_by_default=False):
            fit_cam = gui.add_button("기본 시점 복원")
            reverse_cam = gui.add_button("반대편에서 보기")
            gui.add_markdown("드래그로 회전하고 휠로 확대합니다.")
            pan_x = gui.add_slider("좌우 이동", min=-6., max=6., step=.2, initial_value=0.)
            pan_y = gui.add_slider("상하 이동", min=-6., max=6., step=.2, initial_value=0.)
            pan_z = gui.add_slider("앞뒤 이동", min=-6., max=6., step=.2, initial_value=0.)
    motion_key = gui.add_html("")
    summary_text = gui.add_markdown("")
    chart = gui.add_html("")

    active_view.content = f"**현재 화면** {start_mode}"
    state = {
        "target_mode": start_mode, "mode": "", "needs_rebuild": True,
        "refresh": True, "position": 0., "step": 0,
        "handles": [], "rows": [], "scale": 1., "layout": "rows",
        "cam_side": 1, "pan": np.zeros(3), "recenter": True,
        "last_theme": True, "steps_per_second": 14.,
    }

    def switch_to(name: str):
        playing.value = False
        state["target_mode"] = name
        state["needs_rebuild"] = True
        active_view.content = f"**현재 화면** {name}"

    @b_error.on_click
    def _(_event):
        switch_to("1차 테스트 · B 오분류")
    @group_btn.on_click
    def _(_event):
        switch_to(f"동작 비교 | {group_split.value} | 전체 | {group_take.value}")

    @error_a.on_click
    def _(_event):
        switch_to("오분류 | 2차 테스트 | A | 01")

    @error_b.on_click
    def _(_event):
        switch_to("오분류 | 2차 테스트 | B | 01")

    @compare.on_click
    def _(_event):
        tag = "최종 모델" if only_final.value and split.value != "1차 테스트" else "모델 비교"
        switch_to(f"{tag} | {split.value} | {action.value[0]} | {take.value}")

    @show_video.on_update
    def _(_event):
        state["needs_rebuild"] = True

    @arrangement.on_update
    def _(_event):
        state["needs_rebuild"] = True

    @mirror_pose.on_update
    def _(_event):
        state["refresh"] = True

    @grid_toggle.on_update
    def _(_event):
        for rig in state["rows"]:
            if rig.get("floor") is not None:
                rig["floor"].visible = bool(grid_toggle.value)

    @white_mode.on_update
    def _(_event):
        state["last_theme"] = bool(white_mode.value)
        apply_theme(not white_mode.value)
        state["refresh"] = True

    for color_handle in color_controls:
        @color_handle.on_update
        def _(_event):
            # Updating colors on existing handle in-place is supported in recent Viser,
            # but rebuilding also works on older installed versions.
            state["needs_rebuild"] = True

    @prev.on_click
    def _(_event):
        playing.value = False
        step_slider.value = max(0, int(step_slider.value) - 1)

    @next_.on_click
    def _(_event):
        playing.value = False
        step_slider.value = min(29, int(step_slider.value) + 1)

    def camera_fit(n: int, layout: str, videos: bool, reset_pan: bool = True):
        if reset_pan:
            state["pan"] = np.zeros(3)
            pan_x.value = 0.
            pan_y.value = 0.
            pan_z.value = 0.
        if layout == "columns":
            dist = 6.2 if n <= 2 else 7.6 if n == 3 else 9.7
            if videos:
                dist += 2.2
            target = np.array([0., .45 if videos else .45, 0.], dtype=np.float64)
            camera_pos = np.array([0., 2.7 if not videos else 1.45, dist * state["cam_side"]])
        else:
            dist = 7.2 if n <= 2 else 9.8 if n == 3 else 12.4 if n == 4 else 20.
            target = np.array([0., 0., 0.], dtype=np.float64)
            camera_pos = np.array([0., 0.8, dist * state["cam_side"]])
        target += state["pan"]
        camera_pos += state["pan"]
        for client in server.get_clients().values():
            try:
                client.camera.up_direction = (0., 1., 0.)
                client.camera.position = tuple(camera_pos)
                client.camera.look_at = tuple(target)
            except Exception as exc:
                print("Camera fit warning:", exc)
        try:
            server.initial_camera.position = tuple(camera_pos)
            server.initial_camera.look_at = tuple(target)
        except Exception:
            pass

    @fit_cam.on_click
    def _(_event):
        state["cam_side"] = 1
        state["refresh"] = True
        camera_fit(len(state["rows"]), state["layout"], state.get("videos", False))

    @reverse_cam.on_click
    def _(_event):
        state["cam_side"] = -state["cam_side"]
        state["refresh"] = True
        camera_fit(len(state["rows"]), state["layout"], state.get("videos", False), reset_pan=False)

    @server.on_client_connect
    def _(client):
        client.camera.up_direction = (0., 1., 0.)
        client.camera.position = (0., 1.45, 11.9)
        client.camera.look_at = (0., .45, 0.)

    # The sliders pan the current camera without resetting its manually chosen orbit angle.
    for pan_handle in (pan_x, pan_y, pan_z):
        @pan_handle.on_update
        def _(_event):
            new_pan = np.asarray([pan_x.value, pan_y.value, pan_z.value], dtype=np.float64)
            delta = new_pan - state["pan"]
            if np.allclose(delta, 0.):
                return
            state["pan"] = new_pan
            for client in server.get_clients().values():
                try:
                    camera = client.camera
                    p0 = np.asarray(camera.position, dtype=np.float64)
                    l0 = np.asarray(camera.look_at, dtype=np.float64)
                    camera.position = tuple(p0 + delta)
                    camera.look_at = tuple(l0 + delta)
                except Exception as e:
                    print("Camera pan warning:", e)

    def get_or_load(stem: str) -> dict:
        if stem not in cache:
            cache[stem] = get_clip(stem, prediction_data)
            print(f"Loaded {stem}: {cache[stem]['detected_frames']}/{cache[stem]['frames']} frames")
        return cache[stem]

    def remove_old():
        for handle in reversed(state["handles"]):
            try:
                handle.remove()
            except Exception:
                pass
        state["handles"].clear()
        state["rows"].clear()

    def rebuild():
        state["needs_rebuild"] = False
        mode = state["target_mode"]
        try:
            clips = [get_or_load(stem) for stem in view_clips(mode)]
        except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as exc:
            playing.value = False
            active_view.content = f"**{mode} 불러오기 실패**"
            summary_text.content = str(exc)
            print("Load failed:", exc, flush=True)
            return
        videos = bool(show_video.value)
        if videos:
            for clip in clips:
                try:
                    if not clip["video"].is_file():
                        raise FileNotFoundError(clip["video"])
                    preload_display_frames(clip)
                except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                    print("3D only for this view:", exc)
                    videos = False
                    break
        remove_old()
        state["mode"] = mode
        state["videos"] = videos
        group = mode.startswith("동작 비교 |")
        final = mode.startswith("최종 모델 |") or mode.startswith("동작 비교 | 2차 테스트 |")
        bars = mode.startswith(("모델 비교 |", "최종 모델 |"))
        overlay = "Final" if final else ("Motion" if group else "All")
        state["overlay"] = overlay
        active_view.content = f"**현재 화면** {mode}"
        durations = [(c["frames"] - 1) / c["fps"] for c in clips]
        # Default 1x shows the 30 normalized poses in the approximate original action duration.
        # --fps > 0 provides an explicit fixed normalized-step rate when desired.
        rate = (float(fps) if fps > 0 else (N_STEPS - 1) / float(np.median(durations)))
        state["steps_per_second"] = max(1., min(30., rate))
        # SAME scale across all displayed skeletons. Class-specific normalization is NOT used.
        typical_heights = [float(np.median(np.ptp(c["pose"][:, :, 1], axis=1))) for c in clips]
        ref = max(float(np.median(typical_heights)), .15)
        state["scale"] = float(np.clip(1.5 / ref, .65, 3.2))
        layout, anchors = layout_spec(len(clips), videos, arrangement.value)
        state["layout"] = layout
        key_entries = []
        for i, (clip, loc) in enumerate(zip(clips, anchors)):
            color = tuple(int(x) for x in color_controls[i % 4].value)
            stem = clip["stem"]
            cls = stem[0]
            if final and group:
                prediction = clip["predictions"].get("cnn_shift")
                cls_info = f" → {prediction['predicted']}" if prediction else " · N/A"
            else:
                cls_info = ""
            key_entries.append(
                f'<li><span aria-hidden="true" style="color:rgb{color}">●</span> '
                f'{(cls + " · " + LABELS[cls]) if group else stem}{cls_info}</li>'
            )
            reference = ground_reference(clip, state["scale"])
            local = pose_for_display(clip, state["step"], state["scale"], mirror_pose.value, reference)
            anchor = np.asarray(loc["sk"], dtype=np.float32)
            world = local + anchor

            bones = server.scene.add_line_segments(
                f"/v7/{i}/bones", points=world[BONES], colors=color, line_width=5.
            )
            points = server.scene.add_point_cloud(
                f"/v7/{i}/joints", points=world,
                colors=np.tile(np.asarray(color, dtype=np.uint8), (33, 1)), point_size=.043
            )
            wrists = [server.scene.add_icosphere(
                f"/v7/{i}/wrist{j}", radius=.064,
                color=(255, 217, 62) if j == 0 else (251, 103, 102),
                position=tuple(world[idx])) for j, idx in enumerate((15, 16))]
            floor = server.scene.add_grid(
                f"/v7/{i}/foot_reference", width=2.5, height=1.8,
                plane="xz", position=loc["ground"],
                cell_color=(95, 105, 120) if not white_mode.value else (180, 185, 195),
                section_color=(140, 146, 158), cell_size=.5, section_size=1.,
                plane_opacity=0., visible=grid_toggle.value
            )
            image_h = None
            if videos:
                card = rotate_for_viser(image_for(clip, state["step"], state["overlay"]))
                if state["cam_side"] == -1:
                    card = np.ascontiguousarray(card[:, ::-1])
                image_h = server.scene.add_image(
                    f"/v7/{i}/video", card, render_width=4.65 if layout == "rows" else 3.25,
                    render_height=2.17 if layout == "rows" else 1.52,
                    position=loc["img"], wxyz=(1., 0., 0., 0.),
                    format="jpeg", jpeg_quality=76,
                )
            hs = [bones, points, *wrists, floor] + ([image_h] if image_h is not None else [])
            state["handles"].extend(hs)
            state["rows"].append({
                "clip": clip, "sk": anchor, "foot_ref": reference,
                "bones": bones, "joints": points, "wrists": wrists,
                "floor": floor, "image": image_h,
            })

        motion_key.visible = group
        motion_key.content = (
            '<ol aria-label="Displayed motions" style="margin:0;padding-inline-start:1.7em">'
            + "".join(key_entries) + "</ol>"
        )
        if group:
            hint = "최종 모델 · 증강 CNN · 2차 테스트 전체 8/8" if final else "동작 비교 · 예측 결과는 모델 비교에서 확인하세요."
        elif bars and "_test_" in clips[0]["stem"]:
            hint = "영상 전체에 대한 예측 확률입니다."
        elif bars:
            hint = "영상 전체의 예측 확률입니다. 증강 CNN이 최종 모델입니다."
        else:
            hint = "정답과 각 모델의 예측을 비교하세요."
        if show_video.value and not videos:
            hint += " 영상 파일을 읽을 수 없어 3D만 표시합니다."
        summary_text.content = hint
        chart.content = "" if group else evidence(clips, overlay, bars, [tuple(map(int, h.value)) for h in color_controls])
        state["refresh"] = True
        camera_fit(len(clips), layout, videos, reset_pan=True)
        print(f"View: {mode} / layout={layout} / video={videos}")

    def render(step: int):
        details = []
        for rig in state["rows"]:
            clip = rig["clip"]
            p = pose_for_display(clip, step, state["scale"], mirror_pose.value, rig["foot_ref"])
            pts = np.asarray(p + rig["sk"], dtype=np.float32)
            rig["bones"].points = pts[BONES]
            rig["joints"].points = pts
            for handle, idx in zip(rig["wrists"], (15, 16)):
                handle.position = tuple(float(v) for v in pts[idx])
            if rig["image"] is not None:
                rgb = image_for(clip, step, state["overlay"])
                rig["image"].image = rotate_for_viser(rgb if state["cam_side"] == 1 else rgb[:, ::-1])
            src_i = int(clip["source_idx"][step])
            details.append(f"{clip['stem']}:{src_i}")
        status.value = f"단계 {step}/29 | " + "; ".join(details)
        state["refresh"] = False

    print("No model training or test reevaluation. Cached frames are for display only.")
    last = time.monotonic()
    last_slider = 0
    open_on_start = True
    try:
        while True:
            if state["needs_rebuild"]:
                rebuild()
                if open_on_start:
                    open_on_start = False
                    open_viewer(server.get_port())
                # Exclude loading/decoding time from playback elapsed time.
                last = time.monotonic()
            now = time.monotonic()
            dt = now - last  # no artificial 0.12s clamp: keep wall-clock pace
            last = now
            requested = int(step_slider.value)
            if requested != last_slider:
                state["position"] = float(requested)
            elif playing.value:
                rate = state["steps_per_second"] * float(speed.value[:-1])
                state["position"] = (state["position"] + dt * rate) % N_STEPS
            step = int(state["position"])
            if step != requested:
                step_slider.value = step
            last_slider = step
            if step != state["step"] or state["refresh"]:
                state["step"] = step
                render(step)
            time.sleep(.007 if playing.value else .025)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description="VENDETTA Viser v7.3 — research tabs and readable model evidence")
    parser.add_argument("--port", type=int, default=8088, help="Viewer port (default: %(default)s)")
    parser.add_argument("--fps", type=float, default=0., help="Normalized display steps per second; 0 (default) = adapt to clip duration")
    args = parser.parse_args()
    if args.fps < 0:
        parser.error("--fps must be zero (auto) or a positive number")
    run_viewer(args.port, args.fps, "동작 비교 | 2차 테스트 | 전체 | 01")


if __name__ == "__main__":
    main()



