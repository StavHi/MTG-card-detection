from http.client import HTTPException
import io
from pathlib import Path
from fastapi.responses import Response
from fastapi import FastAPI, UploadFile
from find_cards import predict
import uvicorn

from video_detection import predict_video

app = FastAPI()


@app.get("/predict-image")
async def index(image_file: UploadFile):
    try:
        contents = image_file.file.read()
        with open(image_file.filename, 'wb') as f:
            f.write(contents)
    except Exception:
        raise HTTPException(status_code=500, detail='Something went wrong')
    finally:
        image_file.file.close()
    file_path = Path(image_file.filename)
    im = predict(file_path)
    image_bytes = io.BytesIO()
    im.save(image_bytes, format="PNG")
    image_bytes = image_bytes.getvalue()
    file_path.unlink()
    return Response(content=image_bytes, media_type="image/png")


@app.get("/predict-video")
async def predict_video_api(video_file: UploadFile):
    # try:
    #     contents = image_file.file.read()
    #     with open(image_file.filename, 'wb') as f:
    #         f.write(contents)
    # except Exception:
    #     raise HTTPException(status_code=500, detail='Something went wrong')
    # finally:
    #     image_file.file.close()
    # file_path = Path(image_file.filename)
    file_path = "test1.mp4"
    im = predict_video(file_path)
    image_bytes = io.BytesIO()
    im.save(image_bytes, format="PNG")
    image_bytes = image_bytes.getvalue()
    file_path.unlink()
    return Response(content=image_bytes, media_type="image/png")


@app.get("/check")
async def check():
    return {"message": "All is okay"}


if __name__ == "__main__":
    uvicorn.run(app)
    print("Check")
