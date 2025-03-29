import io
from fastapi import FastAPI, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from find_cards import predict
import uvicorn

from utils import post_process_data, save_temp_file
from video_detection import predict_video

app = FastAPI()


# Run website with python -m http.server 5500
# Allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500",
                   "http://127.0.0.1:5500",
                   "http://localhost:8000",
                   "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)


@app.post("/predict-image")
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


@app.post("/get-cards-in-image")
async def index(image_file: UploadFile):
    file_path = save_temp_file(image_file)
    cards_data = predict(file_path)
    file_path.unlink()
    excel_bytes = post_process_data(cards_data)
    return StreamingResponse(
        excel_bytes,
        media_type="application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet",
        headers={"Content-Disposition":
                 "attachment; filename=cards_data.xlsx"})


@app.post("/predict-video")
async def predict_video_api(video_file: UploadFile):
    file_path = save_temp_file(video_file)
    cards_data = predict_video(file_path)
    file_path.unlink()
    excel_bytes = post_process_data(cards_data)
    return StreamingResponse(excel_bytes,
                             media_type="application/vnd.openxmlformats-"
                             "officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": "attachment;"
                                      " filename=cards_data.xlsx"})


@app.get("/check")
async def check():
    return {"message": "All is okay"}


if __name__ == "__main__":
    uvicorn.run(app)
    print("Check")
