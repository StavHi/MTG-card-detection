from pathlib import Path
from typing import Optional
from ultralytics import YOLO


def train_model(last_weights: Optional[Path] = None):
    model_weights = "yolo11n-seg.pt"
    if last_weights is not None:
        model_weights = last_weights
    model = YOLO(model_weights)
    model.train(data="dataset.yaml", batch=16, epochs=100, imgsz=640)


if __name__ == "__main__":
    train_model()
