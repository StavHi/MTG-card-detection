import io
from fastapi import FastAPI, UploadFile
from find_cards import predict
import uvicorn

from utils import save_temp_file
from video_detection import predict_video

app = FastAPI()


@app.get("/predict-image")
async def predict_image(image_file: UploadFile):
    """
    Returns the image with the cards that are predited by YOLO model.
    """
    file_path = save_temp_file(image_file)
    im = predict_image(file_path)
    image_bytes = io.BytesIO()
    im.save(image_bytes, format="PNG")
    image_bytes = image_bytes.getvalue()
    file_path.unlink()


@app.get("/get-cards-in-image")
async def index(image_file: UploadFile):
    file_path = save_temp_file(image_file)
    cards_data = predict(file_path)
    file_path.unlink


@app.get("/predict-video")
async def predict_video_api(video_file: UploadFile):
    file_path = save_temp_file(video_file)
    cards_data = predict_video(file_path)
    file_path.unlink()


@app.get("/check")
async def check():
    return {"message": "All is okay"}


if __name__ == "__main__":
    uvicorn.run(app)
    print("Check")
