"""Inference module: loads the exported model ONCE and turns image bytes into detections.

Flask (app.py) never touches the model directly; it only calls `Detector.predict_bytes`.
The same function is used by the parity check, so the app and the notebook share one code path
for decoding and prediction settings.
"""
import base64
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "model"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes are not a usable image (shown to the user as a message)."""


def load_config(model_dir=MODEL_DIR):
    cfg_path = Path(model_dir) / "model_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{cfg_path} not found - copy the exported model folder from Colab into model/")
    return json.loads(cfg_path.read_text())


def decode_image(data: bytes) -> np.ndarray:
    """Bytes -> BGR uint8 array, exactly like cv2.imread does for files in the notebook."""
    if not data:
        raise InvalidImageError("The file is empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImageError("The file could not be read as an image. Please upload a JPG or PNG photo.")
    h, w = img.shape[:2]
    if min(h, w) < 32:
        raise InvalidImageError(f"The image is too small ({w}x{h} px). Use a drone photo of at least 32x32 px.")
    return img


class Detector:
    def __init__(self, model_dir=MODEL_DIR, device="cpu"):
        from ultralytics import RTDETR, YOLO   # imported here so the web layer can be tested without torch

        self.cfg = load_config(model_dir)
        weights = Path(model_dir) / self.cfg["weights"]
        if not weights.exists():
            raise FileNotFoundError(f"Model weights {weights} not found.")
        model_cls = RTDETR if self.cfg["architecture"].lower().startswith("rtdetr") else YOLO
        self.model = model_cls(str(weights))
        self.device = device
        self.classes = self.cfg["classes"]          # e.g. {"0": {"code": "LC", "name": "Longitudinal crack"}, ...}
        self.imgsz = int(self.cfg["imgsz"])
        self.conf = float(self.cfg["conf_threshold"])

    def predict_array(self, img_bgr: np.ndarray, conf=None):
        conf = self.conf if conf is None else conf
        t0 = time.perf_counter()
        res = self.model.predict(img_bgr, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        dets = []
        b = res.boxes
        for (x0, y0, x1, y1), sc, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
            info = self.classes[str(c)]
            dets.append(dict(code=info["code"], name=info["name"], confidence=round(float(sc), 4),
                             box=[round(float(v), 1) for v in (x0, y0, x1, y1)]))
        dets.sort(key=lambda d: -d["confidence"])
        h, w = img_bgr.shape[:2]
        return dict(detections=dets, n_detections=len(dets), inference_ms=round(ms, 1),
                    image_size=[w, h], conf_threshold=conf, model=self.cfg["architecture"])

    def predict_bytes(self, data: bytes, conf=None):
        img = decode_image(data)
        out = self.predict_array(img, conf)
        out["annotated_jpeg_b64"] = draw(img, out["detections"])
        return out


COLOURS = {"LC": (31, 119, 180), "TC": (255, 127, 14), "OC": (44, 160, 44),
           "AC": (214, 39, 40), "RP": (148, 103, 189), "PH": (227, 119, 194)}   # RGB


def draw(img_bgr, dets, max_side=1280):
    """Draw boxes + 'CODE 0.87' labels and return a base64 JPEG for the result page."""
    img = img_bgr.copy()
    s = max(img.shape[:2]) / 1000
    for d in dets:
        r, g, bl = COLOURS.get(d["code"], (255, 255, 0))
        x0, y0, x1, y1 = map(int, d["box"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (bl, g, r), max(2, int(3 * s)))
        label = f'{d["code"]} {d["confidence"]:.2f}'
        fs = 0.6 * s + 0.3
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(2 * s)))
        cv2.rectangle(img, (x0, max(0, y0 - th - 8)), (x0 + tw + 6, y0), (bl, g, r), -1)
        cv2.putText(img, label, (x0 + 3, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, int(2 * s)))
    k = max_side / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()
