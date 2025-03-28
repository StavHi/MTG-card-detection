from http.client import HTTPException
from pathlib import Path
from fastapi import FastAPI, UploadFile
app = FastAPI()


def save_temp_file(file: UploadFile) -> Path:
    try:
        contents = file.file.read()
        with open(file.filename, 'wb') as f:
            f.write(contents)
    except Exception:
        raise HTTPException(status_code=500, detail='Something went wrong')
    finally:
        file.file.close()
    file_path = Path(file.filename)
    return file_path
