"""RetailMind vision module: classify product images and find objects in them."""
import json

import numpy as np
from tensorflow import keras

from src.config import ROOT
from src.images import IMAGE_SIZE

MODEL_DIR = ROOT / "models"
_cache = {}   # models are loaded once and reused


def load_classifier():
    if "classifier" not in _cache:
        model = keras.models.load_model(MODEL_DIR / "catalog_transfer.keras")
        with open(MODEL_DIR / "catalog_classes.json") as f:
            class_names = json.load(f)
        _cache["classifier"] = (model, class_names)
    return _cache["classifier"]


def load_catalog_image(image_path):
    img = keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    return keras.utils.img_to_array(img)


def classify_image(image_path) -> dict:
    """Which catalog category is this product?"""
    model, class_names = load_classifier()
    image = load_catalog_image(image_path)
    probs = model.predict(image[np.newaxis], verbose=0)[0]
    best = int(probs.argmax())
    return {"category": class_names[best], "confidence": round(float(probs[best]), 3)}


def detect_objects(image_path, conf=0.25) -> list:
    """Find objects with a pretrained YOLO model. Returns label, confidence and box [x1, y1, x2, y2]."""
    if "detector" not in _cache:
        from ultralytics import YOLO
        _cache["detector"] = YOLO("yolov8n.pt")
    result = _cache["detector"](str(image_path), conf=conf, verbose=False)[0]

    found = []
    for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        found.append({
            "label": result.names[int(cls)],
            "confidence": round(score, 3),
            "box": [round(v) for v in box],
        })
    return found


def analyse_image(image_path) -> dict:
    """The upgraded vision module in one call: classifier + detector."""
    return {
        "classification": classify_image(image_path),
        "detections": detect_objects(image_path),
    }
