"""
ppe_detector.py

Core detection engine for the AI PPE Compliance system.

Pipeline:
  1. A YOLOv8n model (pretrained on COCO) locates every "person" in the frame.
     This part is a real, trained deep-learning object detector.
  2. For each detected person, the region is split into three zones
     (head / torso / lower-face) and each zone is checked against HSV
     color ranges typical of hard hats, hi-vis vests, and surgical/cloth
     masks. This is a fast, dependency-light heuristic layer.

WHY A HEURISTIC LAYER AND NOT A DEDICATED PPE MODEL:
  This sandbox only has outbound network access to package registries
  (PyPI, npm, GitHub release assets, etc.), not to model hubs such as
  Hugging Face. There is no way to download PPE-specific detector
  weights (e.g. a YOLOv8 model fine-tuned on a hard-hat/vest dataset)
  here. The color-based heuristic gives you a fully working, deployable
  pipeline today. Swapping in a real PPE-trained model later is a
  one-function change -- see `load_ppe_model()` below and the README.

Returns, for every person found: bounding box, per-item PPE status
(helmet / vest / mask), and an overall compliant flag.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np
import cv2

try:
    from ultralytics import YOLO
except ImportError as e:
    raise ImportError(
        "ultralytics is required. Install with: pip install ultralytics"
    ) from e


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PERSON_CLASS_ID = 0          # COCO class id for "person"
PERSON_CONF_THRESHOLD = 0.45
MIN_COVERAGE = 0.12          # fraction of a zone that must match a color to count as "present"

# HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255)
HELMET_COLOR_RANGES = [
    ((0, 0, 200), (179, 40, 255)),      # white
    ((18, 90, 120), (35, 255, 255)),    # yellow
    ((0, 100, 100), (10, 255, 255)),    # red (low hue)
    ((160, 100, 100), (179, 255, 255)), # red (high hue)
    ((90, 80, 80), (130, 255, 255)),    # blue
    ((8, 120, 140), (18, 255, 255)),    # orange
]

VEST_COLOR_RANGES = [
    ((18, 120, 150), (35, 255, 255)),   # hi-vis yellow
    ((35, 80, 120), (85, 255, 255)),    # hi-vis lime/green
    ((8, 150, 150), (18, 255, 255)),    # hi-vis orange
]

MASK_COLOR_RANGES = [
    ((0, 0, 190), (179, 35, 255)),      # white/light-blue surgical mask
    ((90, 40, 120), (120, 180, 255)),   # pale blue surgical mask
    ((0, 0, 0), (179, 255, 40)),        # black cloth mask
]


@dataclass
class PersonResult:
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    helmet: bool
    vest: bool
    mask: bool
    confidence: float

    @property
    def compliant(self) -> bool:
        return self.helmet and self.vest and self.mask


@dataclass
class FrameResult:
    people: List[PersonResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.people)

    @property
    def compliant_count(self) -> int:
        return sum(1 for p in self.people if p.compliant)

    @property
    def violation_count(self) -> int:
        return self.total - self.compliant_count


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

_model = None


def load_ppe_model(weights_path: str = "yolov8n.pt"):
    """
    Loads the person detector.

    To upgrade to a real, dedicated PPE-trained model: point weights_path
    at a YOLOv8 .pt file trained on a hard-hat/vest/mask dataset (classes
    like 'helmet', 'no-helmet', 'vest', 'no-vest' ...), and replace the
    heuristic checks in `_check_zone_color` with a direct read of that
    model's class predictions instead.
    """
    global _model
    if _model is None:
        _model = YOLO(weights_path)
    return _model


# ---------------------------------------------------------------------------
# Heuristic PPE zone checks
# ---------------------------------------------------------------------------

def _color_coverage(hsv_region: np.ndarray, ranges) -> float:
    if hsv_region.size == 0:
        return 0.0
    mask_total = np.zeros(hsv_region.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        m = cv2.inRange(hsv_region, np.array(lower), np.array(upper))
        mask_total = cv2.bitwise_or(mask_total, m)
    return float(np.count_nonzero(mask_total)) / mask_total.size


def _check_person(frame: np.ndarray, bbox) -> Tuple[bool, bool, bool]:
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    w = x2 - x1
    if h <= 0 or w <= 0:
        return False, False, False

    # Zones, as fractions of the person's bounding box height
    head_zone = frame[y1: y1 + int(h * 0.18), x1:x2]
    face_zone = frame[y1 + int(h * 0.12): y1 + int(h * 0.30), x1:x2]
    torso_zone = frame[y1 + int(h * 0.25): y1 + int(h * 0.65), x1:x2]

    def cov(zone, ranges):
        if zone.size == 0:
            return 0.0
        hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
        return _color_coverage(hsv, ranges)

    helmet = cov(head_zone, HELMET_COLOR_RANGES) >= MIN_COVERAGE
    mask = cov(face_zone, MASK_COLOR_RANGES) >= MIN_COVERAGE
    vest = cov(torso_zone, VEST_COLOR_RANGES) >= MIN_COVERAGE

    return helmet, vest, mask


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_frame(frame: np.ndarray) -> FrameResult:
    """Run person detection + PPE heuristics on a single BGR frame."""
    model = load_ppe_model()
    results = model.predict(
        frame, classes=[PERSON_CLASS_ID], conf=PERSON_CONF_THRESHOLD, verbose=False
    )

    frame_h, frame_w = frame.shape[:2]
    people: List[PersonResult] = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame_w, x2), min(frame_h, y2)
            conf = float(box.conf[0])

            helmet, vest, mask = _check_person(frame, (x1, y1, x2, y2))
            people.append(
                PersonResult(
                    bbox=(x1, y1, x2, y2),
                    helmet=helmet,
                    vest=vest,
                    mask=mask,
                    confidence=conf,
                )
            )

    return FrameResult(people=people)


def draw_annotations(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    """Draw bounding boxes + PPE status labels onto a copy of the frame."""
    out = frame.copy()
    for p in result.people:
        x1, y1, x2, y2 = p.bbox
        color = (46, 204, 113) if p.compliant else (72, 72, 229)  # green / red (BGR)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = "COMPLIANT" if p.compliant else "VIOLATION"
        cv2.rectangle(out, (x1, y1 - 22), (x1 + 130, y1), color, -1)
        cv2.putText(
            out, label, (x1 + 4, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )

        tags = []
        tags.append(("Helmet", p.helmet))
        tags.append(("Vest", p.vest))
        tags.append(("Mask", p.mask))
        ty = y2 + 16
        for name, ok in tags:
            tag_color = (46, 204, 113) if ok else (72, 72, 229)
            cv2.putText(
                out, f"{'OK' if ok else 'X'} {name}", (x1, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, tag_color, 1, cv2.LINE_AA
            )
            ty += 16

    return out
