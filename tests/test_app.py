"""Tests for the web layer.  Run:  python -m pytest -q

By default a small fake detector is used, so the tests run in seconds without the model.
Set REAL_MODEL=1 to run the same tests against the exported model in model/.
"""
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app                      # noqa: E402
from inference import decode_image, draw        # noqa: E402


class FakeDetector:
    conf = 0.25
    cfg = {"architecture": "fake"}

    def predict_bytes(self, data, conf=None):
        img = decode_image(data)                 # same validation as the real detector
        dets = [dict(code="TC", name="Transverse crack", confidence=0.9, box=[5, 5, 30, 20])]
        return dict(detections=dets, n_detections=1, inference_ms=1.0, image_size=[img.shape[1], img.shape[0]],
                    conf_threshold=conf or self.conf, model="fake", annotated_jpeg_b64=draw(img, dets))


@pytest.fixture(scope="module")
def client():
    det = None if os.environ.get("REAL_MODEL") == "1" else FakeDetector()
    app = create_app(det)
    app.config["TESTING"] = True
    return app.test_client()


def jpeg(w=320, h=240):
    img = np.full((h, w, 3), 90, np.uint8)
    cv2.line(img, (10, 100), (300, 120), (20, 20, 20), 3)
    return cv2.imencode(".jpg", img)[1].tobytes()


def post(client, data, name, url="/api/predict"):
    return client.post(url, data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def test_valid_image_json(client):
    r = post(client, jpeg(), "road.jpg")
    assert r.status_code == 200
    j = r.get_json()
    assert "detections" in j and "purpose" in j
    for d in j["detections"]:
        assert 0 <= d["confidence"] <= 1


def test_valid_image_html(client):
    r = post(client, jpeg(), "road.jpg", url="/predict")
    assert r.status_code == 200 and b"What this system is for" in r.data


@pytest.mark.parametrize("data,name,msg", [
    (b"hello, I am not an image", "notes.txt", "not supported"),
    (b"", "empty.jpg", "empty"),
    (b"\xff\xd8\xff\xe0 this is not really a jpeg", "broken.jpg", "could not be read"),
    (jpeg(16, 16), "tiny.jpg", "too small"),
])
def test_invalid_inputs_give_message_not_crash(client, data, name, msg):
    r = post(client, data, name)
    assert r.status_code == 400
    assert msg in r.get_json()["error"]


def test_no_file_selected(client):
    r = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and "No file" in r.get_json()["error"]


def test_bad_confidence(client):
    r = client.post("/api/predict", data={"image": (io.BytesIO(jpeg()), "a.jpg"), "conf": "abc"},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_invalid_input_html_shows_message(client):
    r = post(client, b"abc", "notes.txt", url="/predict")
    assert r.status_code == 400 and b"not supported" in r.data
