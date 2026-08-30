"""
app.py

Flask web server for the AI PPE Compliance system.

Architecture:
  Browser (getUserMedia) --captures webcam frame every ~600ms-->
  POST /api/detect (base64 JPEG) --> Flask --> ppe_detector.analyze_frame()
  <-- JSON (per-person status + annotated image) <--

Doing detection this way (client captures, server processes single frames)
means the server does NOT need physical camera access, so this works the
same whether you run it on your laptop or deploy it to a remote host.

Run locally:
    pip install -r requirements.txt
    python app.py
    -> open http://localhost:5000

Run in production:
    gunicorn -w 1 -b 0.0.0.0:8000 app:app
    (keep workers=1 unless you specifically shard the model per worker --
     loading multiple YOLO instances multiplies memory use)
"""

import base64
import time
from io import BytesIO

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify

from ppe_detector import analyze_frame, draw_annotations, load_ppe_model

app = Flask(__name__)

# Warm up the model at startup so the first request isn't slow.
load_ppe_model()


def _decode_base64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    return frame


def _encode_base64_image(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/detect", methods=["POST"])
def detect():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "missing 'image' field"}), 400

    t0 = time.time()
    try:
        frame = _decode_base64_image(image_data)
    except Exception as exc:
        return jsonify({"error": f"bad image: {exc}"}), 400

    result = analyze_frame(frame)
    annotated = draw_annotations(frame, result)

    response = {
        "total": result.total,
        "compliant_count": result.compliant_count,
        "violation_count": result.violation_count,
        "people": [
            {
                "bbox": list(p.bbox),
                "helmet": p.helmet,
                "vest": p.vest,
                "mask": p.mask,
                "compliant": p.compliant,
                "confidence": round(p.confidence, 3),
            }
            for p in result.people
        ],
        "annotated_image": _encode_base64_image(annotated),
        "latency_ms": round((time.time() - t0) * 1000, 1),
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
