from __future__ import annotations

import threading
import time
import math
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import requests
from flask import Flask, Response, jsonify, request, send_from_directory


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "yolo11n.onnx"
CAMERA_URL = "https://cctv-ss03.thb.gov.tw:443/T1B-018K+390"
CAMERA_PAGE = "https://www.twipcam.com/cam/t1b-18k-390"
CAMERA_NAME = "台1乙線 18K+390"
FOG_CAMERA_URL = "https://cctv-ss04.thb.gov.tw/T14A-31K+500?t=1798514397096"
FOG_CAMERA_NAME = "T14A 31K+500"
INPUT_SIZE = 640
TARGET_CLASS_IDS = np.array([0, 2, 3], dtype=np.int64)  # COCO: person, car, motorcycle
CLASS_NAMES = {0: "person", 2: "car", 3: "motorcycle"}
CLASS_COLORS = {
    "person": (65, 65, 255),       # red in BGR
    "car": (65, 224, 164),         # green in BGR
    "motorcycle": (255, 150, 65),  # blue in BGR
}
SCORE_THRESHOLD = 0.28
NMS_THRESHOLD = 0.45
DETECTION_CLASSES = {"car": 2, "motorcycle": 3, "person": 0}
DEFAULT_DETECTION_SETTINGS = {
    "enabled": True,
    "confidence": SCORE_THRESHOLD,
    "classes": {"car": True, "motorcycle": True, "person": True},
    "colors": {"car": "#a4e041", "motorcycle": "#4196ff", "person": "#ff4141"},
}
detection_settings = {
    "enabled": DEFAULT_DETECTION_SETTINGS["enabled"],
    "confidence": DEFAULT_DETECTION_SETTINGS["confidence"],
    "classes": dict(DEFAULT_DETECTION_SETTINGS["classes"]),
    "colors": dict(DEFAULT_DETECTION_SETTINGS["colors"]),
}

app = Flask(__name__, static_folder=None)

state_lock = threading.Condition()
latest_jpeg: bytes | None = None
frame_sequence = 0
status = {
    "state": "starting",
    "connected": False,
    "message": "正在載入汽車偵測模型…",
    "car_count": 0,
    "motorcycle_count": 0,
    "person_count": 0,
    "inference_ms": None,
    "fps": 0.0,
    "frame_time": None,
    "width": None,
    "height": None,
    "model": "YOLO11n ONNX",
    "camera": CAMERA_NAME,
    "detection_enabled": True,
}
fog_latest_jpeg: bytes | None = None
fog_frame_sequence = 0
fog_status = {
    "state": "starting",
    "connected": False,
    "message": "正在連接起霧辨識影像…",
    "fog_index": None,
    "fog_level": "分析中",
    "contrast": None,
    "saturation": None,
    "edge_density": None,
    "sharpness": None,
    "inference_ms": None,
    "fps": 0.0,
    "frame_time": None,
    "width": None,
    "height": None,
    "camera": FOG_CAMERA_NAME,
}


def set_status(**values: object) -> None:
    with state_lock:
        status.update(values)
        state_lock.notify_all()


def extract_jpegs(url: str, referer: str = CAMERA_PAGE):
    """Read JPEG frames from the highway agency's multipart MJPEG response."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    }
    if referer:
        headers["Referer"] = referer
    with requests.get(url, headers=headers, stream=True, timeout=(12, 45)) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "multipart" not in content_type and "image/" not in content_type:
            raise RuntimeError(f"Unexpected camera response: {content_type or 'unknown content type'}")

        buffer = bytearray()
        for chunk in response.iter_content(chunk_size=16384):
            if not chunk:
                continue
            buffer.extend(chunk)
            while True:
                start = buffer.find(b"\xff\xd8")
                if start < 0:
                    if len(buffer) > 2:
                        del buffer[:-1]
                    break
                end = buffer.find(b"\xff\xd9", start + 2)
                if end < 0:
                    if start > 0:
                        del buffer[:start]
                    break
                jpeg = bytes(buffer[start : end + 2])
                del buffer[: end + 2]
                yield jpeg

            # Prevent unbounded growth if the upstream sends malformed multipart data.
            if len(buffer) > 8_000_000:
                del buffer[:-1_000_000]


class CarDetector:
    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(2, min(8, (threading.active_count() or 2)))
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def letterbox(frame: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = frame.shape[:2]
        scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x = (INPUT_SIZE - resized_width) / 2
        pad_y = (INPUT_SIZE - resized_height) / 2
        left = int(round(pad_x - 0.1))
        right = int(round(pad_x + 0.1))
        top = int(round(pad_y - 0.1))
        bottom = int(round(pad_y + 0.1))
        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return canvas, scale, pad_x, pad_y

    def detect(
        self,
        frame: np.ndarray,
        confidence: float = SCORE_THRESHOLD,
        enabled_classes: set[str] | None = None,
    ) -> tuple[np.ndarray, list[tuple[int, int, int, int, float, str]], float]:
        started = time.perf_counter()
        selected_class_ids = [
            class_id for name, class_id in DETECTION_CLASSES.items()
            if enabled_classes is None or name in enabled_classes
        ]
        if not selected_class_ids:
            return frame, [], 0.0
        height, width = frame.shape[:2]
        canvas, scale, pad_x, pad_y = self.letterbox(frame)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) / 255.0
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        predictions = output[0]
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        target_ids = np.asarray(selected_class_ids, dtype=np.int64)
        target_scores = predictions[:, 4 + target_ids]
        best_target_index = np.argmax(target_scores, axis=1)
        scores = np.max(target_scores, axis=1)
        class_ids = target_ids[best_target_index]
        selected = scores >= confidence
        if not np.any(selected):
            return frame, [], (time.perf_counter() - started) * 1000

        candidates = predictions[selected]
        candidate_scores = scores[selected]
        candidate_class_ids = class_ids[selected]
        centers_x = candidates[:, 0]
        centers_y = candidates[:, 1]
        box_widths = candidates[:, 2]
        box_heights = candidates[:, 3]

        x1 = np.clip((centers_x - box_widths / 2 - pad_x) / scale, 0, width - 1)
        y1 = np.clip((centers_y - box_heights / 2 - pad_y) / scale, 0, height - 1)
        x2 = np.clip((centers_x + box_widths / 2 - pad_x) / scale, 0, width - 1)
        y2 = np.clip((centers_y + box_heights / 2 - pad_y) / scale, 0, height - 1)

        boxes_for_nms = []
        valid = []
        valid_class_ids = []
        for index in range(len(candidate_scores)):
            left = int(x1[index])
            top = int(y1[index])
            right = int(x2[index])
            bottom = int(y2[index])
            if right <= left or bottom <= top:
                continue
            boxes_for_nms.append([left, top, right - left, bottom - top])
            valid.append(index)
            valid_class_ids.append(int(candidate_class_ids[index]))

        if not boxes_for_nms:
            return frame, [], (time.perf_counter() - started) * 1000

        valid_scores = [float(candidate_scores[index]) for index in valid]
        detections = []
        for class_id in selected_class_ids:
            class_indices = [i for i, candidate_id in enumerate(valid_class_ids) if candidate_id == class_id]
            if not class_indices:
                continue
            class_boxes = [boxes_for_nms[i] for i in class_indices]
            class_scores = [valid_scores[i] for i in class_indices]
            kept = cv2.dnn.NMSBoxes(class_boxes, class_scores, confidence, NMS_THRESHOLD)
            kept_indices = np.asarray(kept).reshape(-1).tolist() if len(kept) else []
            class_name = CLASS_NAMES[class_id]
            for kept_index in kept_indices:
                left, top, box_width, box_height = class_boxes[kept_index]
                detections.append(
                    (left, top, left + box_width, top + box_height, class_scores[kept_index], class_name)
                )
        detections.sort(key=lambda item: item[4], reverse=True)

        elapsed_ms = (time.perf_counter() - started) * 1000
        return frame, detections, elapsed_ms

    def annotate(
        self,
        frame: np.ndarray,
        detections: list[tuple[int, int, int, int, float, str]],
        fps: float,
        colors: dict[str, tuple[int, int, int]] | None = None,
        enabled: bool = True,
    ) -> np.ndarray:
        annotated = frame.copy()
        height, width = annotated.shape[:2]
        colors = colors or CLASS_COLORS
        counts = {name: sum(1 for detection in detections if detection[5] == name) for name in CLASS_COLORS}
        banner = (
            f"CAR {counts['car']}  MOTO {counts['motorcycle']}  PERSON {counts['person']}"
            if enabled else "DETECTION PAUSED"
        )
        banner_scale = max(0.36, min(0.52, width / 700))
        banner_thickness = 1
        (banner_width, banner_height), banner_baseline = cv2.getTextSize(
            banner, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, banner_thickness
        )
        banner_right = min(width - 4, 10 + banner_width + 14)
        banner_bottom = min(height - 4, 8 + banner_height + banner_baseline + 10)
        cv2.rectangle(annotated, (8, 8), (banner_right, banner_bottom), (9, 20, 30), -1)
        cv2.putText(
            annotated,
            banner,
            (15, 8 + banner_height + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            banner_scale,
            (240, 249, 255),
            banner_thickness,
            cv2.LINE_AA,
        )

        font_scale = max(0.30, min(0.42, width / 800))
        thickness = 1
        safe_top = banner_bottom + 4
        occupied = [(8, 8, banner_right, banner_bottom)]
        short_names = {"car": "CAR", "motorcycle": "MOTO", "person": "PERSON"}
        for left, top, right, bottom, score, class_name in detections:
            color = colors[class_name]
            box_thickness = max(2, round(width / 400 * 2))
            cv2.rectangle(annotated, (left, top), (right, bottom), color, box_thickness)

            label = f"{short_names[class_name]} {score:.0%}"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            label_width = min(width, text_width + 8)
            label_height = text_height + baseline + 6
            candidates = [
                (left, top - label_height - 2),
                (left, bottom + 2),
                (right - label_width, top - label_height - 2),
                (right - label_width, bottom + 2),
                (left, top + 2),
            ]
            chosen = None
            for candidate_x, candidate_y in candidates:
                label_left = max(0, min(width - label_width, candidate_x))
                label_top = max(safe_top, min(height - label_height, candidate_y))
                rect = (label_left, label_top, label_left + label_width, label_top + label_height)
                overlaps = any(
                    not (rect[2] <= other[0] or rect[0] >= other[2] or rect[3] <= other[1] or rect[1] >= other[3])
                    for other in occupied
                )
                if not overlaps:
                    chosen = rect
                    break
            if chosen is None:
                continue

            label_left, label_top, label_right, label_bottom = chosen
            cv2.rectangle(annotated, (label_left, label_top), (label_right, label_bottom), color, -1)
            cv2.putText(
                annotated,
                label,
                (label_left + 4, label_top + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (7, 18, 27),
                thickness,
                cv2.LINE_AA,
            )
            occupied.append(chosen)
        return annotated


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def detection_color_map(settings: dict[str, object]) -> dict[str, tuple[int, int, int]]:
    colors = settings["colors"]
    assert isinstance(colors, dict)
    result: dict[str, tuple[int, int, int]] = {}
    for name, fallback in CLASS_COLORS.items():
        value = str(colors.get(name, DEFAULT_DETECTION_SETTINGS["colors"][name])).lstrip("#")
        red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
        result[name] = (blue, green, red)
    return result


def copy_detection_settings() -> dict[str, object]:
    with state_lock:
        return {
            "enabled": detection_settings["enabled"],
            "confidence": detection_settings["confidence"],
            "classes": dict(detection_settings["classes"]),
            "colors": dict(detection_settings["colors"]),
        }


class FogClassifier:
    """Estimate haze from contrast, saturation, dark-channel, edges, and sharpness."""

    def __init__(self) -> None:
        self.smoothed_index: float | None = None

    def analyze(self, frame: np.ndarray) -> dict[str, float | str]:
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(width, height))
        if scale < 1.0:
            analysis = cv2.resize(
                frame,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            analysis = frame

        gray = cv2.cvtColor(analysis, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(analysis, cv2.COLOR_BGR2HSV)
        p10, p90 = np.percentile(gray, [10, 90])
        contrast = float((p90 - p10) / 255.0)
        saturation = float(hsv[:, :, 1].mean() / 255.0)
        min_channel = np.min(analysis, axis=2)
        patch = max(3, int(round(min(analysis.shape[:2]) * 0.04)))
        if patch % 2 == 0:
            patch += 1
        dark_channel = cv2.erode(
            min_channel,
            cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)),
        )
        dark_mean = float(dark_channel.mean() / 255.0)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges) / edges.size)
        laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        contrast_haze = clamp01((0.52 - contrast) / 0.32)
        saturation_haze = clamp01((0.18 - saturation) / 0.14)
        dark_haze = clamp01((dark_mean - 0.20) / 0.18)
        edge_haze = clamp01((0.12 - edge_density) / 0.09)
        sharpness_haze = clamp01((450.0 - laplacian_variance) / 350.0)
        raw_index = (
            0.32 * contrast_haze
            + 0.12 * saturation_haze
            + 0.20 * dark_haze
            + 0.20 * edge_haze
            + 0.16 * sharpness_haze
        )
        if self.smoothed_index is None:
            self.smoothed_index = raw_index
        else:
            self.smoothed_index = 0.72 * self.smoothed_index + 0.28 * raw_index

        if self.smoothed_index >= 0.62:
            level = "疑似起霧"
        elif self.smoothed_index >= 0.43:
            level = "能見度偏低"
        else:
            level = "未見明顯起霧"

        return {
            "fog_index": round(self.smoothed_index, 3),
            "fog_level": level,
            "contrast": round(contrast, 3),
            "saturation": round(saturation, 3),
            "edge_density": round(edge_density, 3),
            "sharpness": round(laplacian_variance, 1),
        }


def annotate_fog(frame: np.ndarray, result: dict[str, float | str]) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    fog_index = float(result["fog_index"])
    level = str(result["fog_level"])
    if fog_index >= 0.62:
        label = f"FOG LIKELY  {fog_index:.0%}"
        color = (45, 115, 255)
    elif fog_index >= 0.43:
        label = f"LOW VISIBILITY  {fog_index:.0%}"
        color = (0, 190, 255)
    else:
        label = f"CLEAR  {fog_index:.0%}"
        color = (65, 224, 164)

    scale = max(0.55, min(1.0, width / 960))
    thickness = max(1, round(scale * 2))
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    right = min(width - 8, 16 + text_width + 24)
    bottom = min(height - 8, 14 + text_height + baseline + 18)
    cv2.rectangle(annotated, (8, 8), (right, bottom), (10, 20, 30), -1)
    cv2.rectangle(annotated, (8, 8), (right, bottom), color, max(1, thickness))
    cv2.putText(
        annotated,
        label,
        (20, 14 + text_height + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (245, 249, 255),
        thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        "VISUAL ESTIMATE",
        (20, min(height - 12, bottom + 26)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.4, scale * 0.55),
        color,
        max(1, thickness),
        cv2.LINE_AA,
    )
    return annotated


def capture_and_detect() -> None:
    global latest_jpeg, frame_sequence
    try:
        detector = CarDetector()
        set_status(state="connecting", message="模型已載入，正在連接即時鏡頭…")
    except Exception as exc:
        set_status(state="error", connected=False, message=f"模型載入失敗：{exc}")
        return

    recent_times: deque[float] = deque(maxlen=24)
    while True:
        try:
            set_status(state="connecting", connected=False, message="正在連接台1乙線即時影像…")
            for jpeg_bytes in extract_jpegs(CAMERA_URL):
                frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                settings = copy_detection_settings()
                detection_enabled = bool(settings["enabled"])
                enabled_classes = {
                    name for name, enabled in settings["classes"].items() if enabled
                }
                if detection_enabled:
                    raw_frame, detections, inference_ms = detector.detect(
                        frame,
                        confidence=float(settings["confidence"]),
                        enabled_classes=enabled_classes,
                    )
                else:
                    raw_frame, detections, inference_ms = frame, [], 0.0
                now = time.monotonic()
                recent_times.append(now)
                fps = (
                    (len(recent_times) - 1) / (recent_times[-1] - recent_times[0])
                    if len(recent_times) > 1 and recent_times[-1] > recent_times[0]
                    else 0.0
                )
                output_frame = detector.annotate(
                    raw_frame,
                    detections,
                    fps,
                    colors=detection_color_map(settings),
                    enabled=detection_enabled,
                )
                encoded_ok, encoded = cv2.imencode(
                    ".jpg", output_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84]
                )
                if not encoded_ok:
                    continue

                frame_time = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
                with state_lock:
                    latest_jpeg = encoded.tobytes()
                    frame_sequence += 1
                    counts = {name: sum(1 for detection in detections if detection[5] == name) for name in CLASS_COLORS}
                    status.update(
                        state="live",
                        connected=True,
                        message="即時影像辨識中" if detection_enabled else "即時影像已連線，辨識已暫停",
                        car_count=counts["car"],
                        motorcycle_count=counts["motorcycle"],
                        person_count=counts["person"],
                        inference_ms=round(inference_ms, 1) if detection_enabled else None,
                        fps=round(fps, 1),
                        frame_time=frame_time,
                        width=int(frame.shape[1]),
                        height=int(frame.shape[0]),
                        detection_enabled=detection_enabled,
                        confidence=float(settings["confidence"]),
                    )
                    state_lock.notify_all()
        except Exception as exc:
            set_status(
                state="reconnecting",
                connected=False,
                message=f"鏡頭連線中斷，3 秒後重試：{type(exc).__name__}",
            )
            time.sleep(3)


def capture_and_classify_fog() -> None:
    global fog_latest_jpeg, fog_frame_sequence
    classifier = FogClassifier()
    recent_times: deque[float] = deque(maxlen=24)
    while True:
        try:
            with state_lock:
                fog_status.update(state="connecting", connected=False, message="正在連接起霧辨識影像…")
                state_lock.notify_all()
            for jpeg_bytes in extract_jpegs(FOG_CAMERA_URL, referer=""):
                frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                started = time.perf_counter()
                result = classifier.analyze(frame)
                inference_ms = (time.perf_counter() - started) * 1000
                annotated = annotate_fog(frame, result)
                encoded_ok, encoded = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 84]
                )
                if not encoded_ok:
                    continue

                now = time.monotonic()
                recent_times.append(now)
                fps = (
                    (len(recent_times) - 1) / (recent_times[-1] - recent_times[0])
                    if len(recent_times) > 1 and recent_times[-1] > recent_times[0]
                    else 0.0
                )
                frame_time = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
                with state_lock:
                    fog_latest_jpeg = encoded.tobytes()
                    fog_frame_sequence += 1
                    fog_status.update(
                        state="live",
                        connected=True,
                        message=str(result["fog_level"]),
                        fog_index=float(result["fog_index"]),
                        fog_level=str(result["fog_level"]),
                        contrast=float(result["contrast"]),
                        saturation=float(result["saturation"]),
                        edge_density=float(result["edge_density"]),
                        sharpness=float(result["sharpness"]),
                        inference_ms=round(inference_ms, 1),
                        fps=round(fps, 1),
                        frame_time=frame_time,
                        width=int(frame.shape[1]),
                        height=int(frame.shape[0]),
                    )
                    state_lock.notify_all()
        except Exception as exc:
            with state_lock:
                fog_status.update(
                    state="reconnecting",
                    connected=False,
                    message=f"起霧影像連線中斷，3 秒後重試：{type(exc).__name__}",
                )
                state_lock.notify_all()
            time.sleep(3)


@app.get("/")
def home():
    return send_from_directory(APP_DIR, "index.html")


@app.get("/api/status")
def api_status():
    feature = request.args.get("feature", "traffic")
    if feature not in {"traffic", "fog"}:
        return jsonify({"error": "feature must be traffic or fog"}), 400
    with state_lock:
        selected_status = fog_status if feature == "fog" else status
        response = dict(selected_status)
        if feature == "traffic":
            response["detection_settings"] = {
                "enabled": detection_settings["enabled"],
                "confidence": detection_settings["confidence"],
                "classes": dict(detection_settings["classes"]),
                "colors": dict(detection_settings["colors"]),
            }
        return jsonify(response)


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "GET":
        return jsonify(copy_detection_settings())

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "請提供 JSON 設定"}), 400

    with state_lock:
        updated = {
            "enabled": detection_settings["enabled"],
            "confidence": detection_settings["confidence"],
            "classes": dict(detection_settings["classes"]),
            "colors": dict(detection_settings["colors"]),
        }
        if "enabled" in payload:
            if not isinstance(payload["enabled"], bool):
                return jsonify({"error": "enabled 必須是布林值"}), 400
            updated["enabled"] = payload["enabled"]

        if "confidence" in payload:
            try:
                confidence = float(payload["confidence"])
            except (TypeError, ValueError):
                return jsonify({"error": "confidence 必須介於 0.10 至 0.90"}), 400
            if not math.isfinite(confidence) or not 0.10 <= confidence <= 0.90:
                return jsonify({"error": "confidence 必須介於 0.10 至 0.90"}), 400
            updated["confidence"] = confidence

        classes = payload.get("classes")
        if classes is not None:
            if not isinstance(classes, dict):
                return jsonify({"error": "classes 必須是物件"}), 400
            for name, value in classes.items():
                if name not in DETECTION_CLASSES or not isinstance(value, bool):
                    return jsonify({"error": "辨識類別設定無效"}), 400
                updated["classes"][name] = value

        colors = payload.get("colors")
        if colors is not None:
            if not isinstance(colors, dict):
                return jsonify({"error": "colors 必須是物件"}), 400
            for name, value in colors.items():
                if name not in DETECTION_CLASSES or not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                    return jsonify({"error": "標註顏色格式無效"}), 400
                updated["colors"][name] = value.lower()

        detection_settings.update(updated)
        status["detection_enabled"] = bool(updated["enabled"])
        status["confidence"] = float(updated["confidence"])
        state_lock.notify_all()
        response = {
            "enabled": updated["enabled"],
            "confidence": updated["confidence"],
            "classes": dict(updated["classes"]),
            "colors": dict(updated["colors"]),
        }
    return jsonify({"settings": response})


@app.get("/api/latest.jpg")
def latest_image():
    feature = request.args.get("feature", "traffic")
    if feature not in {"traffic", "fog"}:
        return jsonify({"error": "feature must be traffic or fog"}), 400
    with state_lock:
        image = fog_latest_jpeg if feature == "fog" else latest_jpeg
    if image is None:
        return jsonify({"error": "尚未收到影像"}), 503
    return Response(image, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/video_feed")
def video_feed():
    feature = request.args.get("feature", "traffic")
    if feature not in {"traffic", "fog"}:
        return jsonify({"error": "feature must be traffic or fog"}), 400

    def generate():
        last_sent = -1
        while True:
            with state_lock:
                def has_new_frame() -> bool:
                    current_sequence = fog_frame_sequence if feature == "fog" else frame_sequence
                    return current_sequence != last_sent

                state_lock.wait_for(has_new_frame, timeout=15)
                current_sequence = fog_frame_sequence if feature == "fog" else frame_sequence
                image = fog_latest_jpeg if feature == "fog" else latest_jpeg
            if image is None or current_sequence == last_sent:
                continue
            last_sent = current_sequence
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(image)}\r\n\r\n".encode("ascii")
                + image
                + b"\r\n"
            )

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


if __name__ == "__main__":
    traffic_worker = threading.Thread(target=capture_and_detect, name="traffic-detector", daemon=True)
    fog_worker = threading.Thread(target=capture_and_classify_fog, name="fog-classifier", daemon=True)
    traffic_worker.start()
    fog_worker.start()
    app.run(host="127.0.0.1", port=8765, threaded=True, use_reloader=False)

