from pathlib import Path
from ultralytics import YOLO
from PIL import Image

WEIGHTS_PATH = "mtg_cards_detect_weights.pt"

def predict(image_path: Path) -> Image:
    model = YOLO(WEIGHTS_PATH)
    prediction = model.predict(image_path)[0]
    prediction_image = prediction.plot()
    prediction_pil = Image.fromarray(prediction_image)
    return prediction_pil

if __name__ == "__main__":
    predict(Path("34.png"))
    