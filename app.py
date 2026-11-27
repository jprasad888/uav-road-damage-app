"""Flask web app: browser -> Flask route -> inference module -> model.

Run:  python app.py      then open http://127.0.0.1:5000
"""
import os
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request

from inference import ALLOWED_EXT, InvalidImageError

BASE = Path(__file__).resolve().parent
SAMPLE_DIR = BASE / "static" / "samples"
MAX_MB = 20

PURPOSE = ("Research prototype from an MSc project. It looks for six kinds of road damage "
           "(longitudinal, transverse, oblique and alligator cracks, repairs and potholes) in top-down "
           "drone photos taken at about 30 m. On held-out drone images it finds roughly one third of the damage "
           "(mAP@0.5 about 0.3) and it misses most potholes. It is a tool to help a person prioritise "
           "inspection, not a replacement for a road engineer, and it should not be trusted on other camera "
           "angles, countries or road types without re-testing.")


def create_app(detector=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

    if detector is None:                      # normal start: load the real model once
        from inference import Detector
        detector = Detector(device=os.environ.get("DEVICE", "cpu"))
    app.detector = detector

    def samples():
        return sorted(p.name for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in ALLOWED_EXT) if SAMPLE_DIR.exists() else []

    def read_upload():
        """Return (bytes, filename) or raise InvalidImageError with a user-friendly message."""
        f = request.files.get("image")
        if f is None or f.filename == "":
            raise InvalidImageError("No file was selected. Please choose a drone image (JPG or PNG).")
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise InvalidImageError(f"'{ext or 'no extension'}' files are not supported. "
                                    f"Please upload one of: {', '.join(sorted(ALLOWED_EXT))}.")
        return f.read(), f.filename

    def conf_arg():
        try:
            c = float(request.values.get("conf", app.detector.conf))
        except ValueError:
            raise InvalidImageError("Confidence threshold must be a number between 0.01 and 0.99.")
        if not 0.01 <= c <= 0.99:
            raise InvalidImageError("Confidence threshold must be between 0.01 and 0.99.")
        return c

    @app.get("/")
    def index():
        return render_template("index.html", purpose=PURPOSE, samples=samples(),
                               conf=app.detector.conf, max_mb=MAX_MB)

    @app.post("/predict")
    def predict_page():
        try:
            data, name = read_upload()
            out = app.detector.predict_bytes(data, conf_arg())
        except InvalidImageError as e:
            return render_template("index.html", purpose=PURPOSE, samples=samples(), conf=app.detector.conf,
                                   max_mb=MAX_MB, error=str(e)), 400
        return render_template("result.html", purpose=PURPOSE, filename=name, r=out)

    @app.get("/sample/<name>")
    def sample(name):
        if name not in samples():
            abort(404)
        out = app.detector.predict_bytes((SAMPLE_DIR / name).read_bytes())
        return render_template("result.html", purpose=PURPOSE, filename=name, r=out)

    @app.post("/api/predict")
    def predict_api():
        try:
            data, name = read_upload()
            out = app.detector.predict_bytes(data, conf_arg())
        except InvalidImageError as e:
            return jsonify(error=str(e)), 400
        if request.args.get("image", "0") != "1":
            out.pop("annotated_jpeg_b64", None)
        out["filename"] = name
        out["purpose"] = PURPOSE
        return jsonify(out)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=app.detector.cfg.get("architecture"))

    @app.errorhandler(413)
    def too_large(_):
        msg = f"The file is larger than {MAX_MB} MB. Please upload a smaller image."
        if request.path.startswith("/api/"):
            return jsonify(error=msg), 413
        return render_template("index.html", purpose=PURPOSE, samples=samples(), conf=app.detector.conf,
                               max_mb=MAX_MB, error=msg), 413

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
