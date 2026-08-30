# Sentry — AI PPE Compliance Console

A webcam-based system that detects people and flags whether they're wearing
helmet, hi-vis vest, and a mask. Ships as a Flask web app you can run
locally or deploy to a server/container.

## How it works

1. **Person detection (real deep learning):** the browser captures webcam
   frames and posts them to the server, where a YOLOv8n model (pretrained
   on COCO) locates every person in the frame.
2. **PPE check (heuristic):** for each detected person, the head, face, and
   torso regions are checked against HSV color ranges typical of hard hats,
   hi-vis vests, and masks (`ppe_detector.py`).
3. The server returns an annotated frame + a JSON compliance summary, which
   the page renders as a live console: bounding boxes, a compliance ledger,
   and a scrolling event log.

**Important limitation, stated plainly:** step 2 is a color-based heuristic,
not a model trained specifically to recognize PPE. It works reasonably
well for solid-colored, high-visibility gear in good lighting, but it will
misfire on unusual colors, backgrounds, or lighting, and it is not
appropriate as the sole basis for real safety-compliance decisions. This
build environment only has network access to package registries (PyPI,
npm, GitHub release assets), not to model hubs like Hugging Face, so a
dedicated PPE-trained detector's weights couldn't be downloaded here.

### Upgrading to a real PPE-trained model

Swap in a YOLOv8 model fine-tuned on a hard-hat/vest/mask dataset (several
exist publicly, e.g. searchable on Roboflow Universe or Hugging Face) and:

1. Point `load_ppe_model()` in `ppe_detector.py` at that weights file.
2. Replace the calls in `_check_person()` with a direct read of the new
   model's class predictions (e.g. `helmet` / `no-helmet` classes) instead
   of the HSV color checks.

Everything else — the Flask routes, the streaming loop, the UI — stays the
same.

## Project structure

```
ppe-system/
├── app.py                 # Flask routes: /, /api/detect, /api/health
├── ppe_detector.py         # YOLOv8 person detection + PPE heuristics
├── templates/
│   └── index.html          # Console UI
├── static/
│   ├── css/style.css
│   └── js/main.js          # Webcam capture loop + live UI updates
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000 and allow camera access. The first request
downloads YOLOv8n weights (~6MB) automatically via `ultralytics`.

## Deploy with Docker

```bash
docker compose up --build
```

Serves on port 8000. For a cloud host (Render, Fly.io, a VM, ECS, etc.),
push this directory as-is — the Dockerfile builds a self-contained image.
Because detection happens on frames the browser sends up, the server
itself never needs camera hardware.

## Deploy with gunicorn directly (no Docker)

```bash
pip install -r requirements.txt
gunicorn -w 1 -b 0.0.0.0:8000 --timeout 120 app:app
```

Keep `-w 1` (one worker) unless you deliberately want multiple YOLO model
copies loaded in memory — each worker loads its own copy.

## API

`POST /api/detect`
```json
{ "image": "data:image/jpeg;base64,..." }
```
Response:
```json
{
  "total": 2,
  "compliant_count": 1,
  "violation_count": 1,
  "people": [
    {"bbox": [x1,y1,x2,y2], "helmet": true, "vest": true, "mask": false, "compliant": false, "confidence": 0.87}
  ],
  "annotated_image": "data:image/jpeg;base64,...",
  "latency_ms": 82.4
}
```

`GET /api/health` → `{"status": "ok"}` — for uptime checks / load balancers.

## Notes on privacy

This app processes frames in memory and does not persist images or video
by default. If you deploy this for real workplace monitoring, add explicit
notice/consent handling and check local labor and privacy law — that's
outside the scope of this codebase.
