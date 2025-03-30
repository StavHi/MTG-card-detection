import io
import traceback
from fastapi import FastAPI, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from find_cards import get_predicted_image, predict
import uvicorn
import logging

from utils import post_process_data, save_temp_file
from video_detection import predict_video

app = FastAPI()


logger = logging.getLogger("API")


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
    Returns the image that is predited by YOLO model.
    """
    file_path = save_temp_file(image_file)
    im = get_predicted_image(file_path)
    image_bytes = io.BytesIO()
    im.save(image_bytes, format="PNG")
    image_bytes = image_bytes.getvalue()
    file_path.unlink()
    return Response(content=image_bytes, media_type="image/png")


@app.post("/get-cards-in-image")
async def index(image_file: UploadFile):
    logger.info("Predicting a single image")
    try:
        file_path = save_temp_file(image_file)
        cards_data = predict(file_path)
        file_path.unlink()
        columns_data = ["name", "lang", "scryfall_uri",
                        "prices_usd", "image_uris"]
        excel_bytes = post_process_data(cards_data, columns_data,
                                        True)
        return StreamingResponse(
            excel_bytes,
            media_type="application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet",
            headers={"Content-Disposition":
                     "attachment; filename=cards_data.xlsx"})
    except Exception as e:
        logger.error(f"Error predicting a single image - {e}")
        logger.error("Traceback:\n" + traceback.format_exc())
        return []  # Return an empty list if an error occurs


@app.post("/predict-video")
async def predict_video_api(video_file: UploadFile):
    logger.info("Predicting a video")
    try:
        file_path = save_temp_file(video_file)
        cards_data = predict_video(file_path)
        file_path.unlink()
        columns_data = ["name", "lang", "scryfall_uri",
                        "prices_usd", "image_uris"]
        excel_bytes = post_process_data(cards_data,
                                        columns_data, True)
        return StreamingResponse(
            excel_bytes, media_type="application/vnd.openxmlformats-"
            "officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment;"
                     " filename=cards_data.xlsx"})
    except Exception as e:
        logger.error(f"Error predicting video - {e}")
        logger.error("Traceback:\n" + traceback.format_exc())
        return []


@app.post("/get-cards-in-image-only-name")
async def index(image_file: UploadFile):
    logger.info("Predicting a single image only by name")
    try:
        file_path = save_temp_file(image_file)
        cards_data = predict(file_path, 
                             query_second_time=False)
        file_path.unlink()
        columns_data = ["name", "scryfall_uri", "image_uris"]
        excel_bytes = post_process_data(cards_data, columns_data,
                                        True)
        return StreamingResponse(
            excel_bytes,
            media_type="application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet",
            headers={"Content-Disposition":
                     "attachment; filename=cards_data.xlsx"})
    except Exception as e:
        logger.error(f"Error predicting a single image - {e}")
        logger.error("Traceback:\n" + traceback.format_exc())
        return []  # Return an empty list if an error occurs


@app.post("/predict-video-only-name")
async def predict_video_api(video_file: UploadFile):
    logger.info("Predicting a video only by name")
    try:
        file_path = save_temp_file(video_file)
        cards_data = predict_video(file_path, 
                                   query_second_time=False)
        file_path.unlink()
        columns_data = ["name", "scryfall_uri", "image_uris"]
        excel_bytes = post_process_data(cards_data, columns_data,
                                        True)
        return StreamingResponse(
            excel_bytes, media_type="application/vnd.openxmlformats-"
            "officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment;"
                     " filename=cards_data.xlsx"})
    except Exception as e:
        logger.error(f"Error predicting video - {e}")
        logger.error("Traceback:\n" + traceback.format_exc())
        return []


@app.get("/check")
async def check():
    return {"message": "All is okay"}


if __name__ == "__main__":
    uvicorn.run(app, timeout_keep_alive=20)
    print("Check")
